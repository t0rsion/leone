use super::*;

impl MetalBackend {
    pub(super) fn tile_words(
        shape: AttentionShape,
        reverse: bool,
    ) -> Result<Vec<u32>, BackendError> {
        let tile_count = Self::attention_tile_count(shape)?;
        let mut words = Vec::new();
        words
            .try_reserve_exact(
                tile_count
                    .checked_mul(6)
                    .ok_or(BackendError::SizeOverflow {
                        field: "batch attention tile descriptors",
                    })?,
            )
            .map_err(|_| {
                BackendError::operation(
                    "prepare Metal attention tiles",
                    "descriptor allocation failed",
                )
            })?;
        for tile in Self::tile_order(tile_count, reverse) {
            words.extend(Self::tile_descriptor(shape, tile)?);
        }
        Ok(words)
    }

    pub(super) fn attention_tile_count(shape: AttentionShape) -> Result<usize, BackendError> {
        Ok(shape
            .max_context()
            .checked_add(ATTENTION_TILE_TOKENS - 1)
            .ok_or(BackendError::SizeOverflow {
                field: "batch attention tile count",
            })?
            / ATTENTION_TILE_TOKENS)
    }

    fn tile_order(tile_count: usize, reverse: bool) -> Vec<usize> {
        if reverse {
            (0..tile_count).rev().collect()
        } else {
            (0..tile_count).collect()
        }
    }

    fn tile_descriptor(shape: AttentionShape, tile: usize) -> Result<[u32; 6], BackendError> {
        let start = tile
            .checked_mul(ATTENTION_TILE_TOKENS)
            .ok_or(BackendError::SizeOverflow {
                field: "batch attention tile start",
            })?;
        let valid = ATTENTION_TILE_TOKENS.min(shape.max_context() - start);
        let offset = start
            .checked_mul(shape.head_dim())
            .ok_or(BackendError::SizeOverflow {
                field: "batch attention tile offset",
            })?;
        Ok([
            as_u32("batch attention tile start", start)?,
            as_u32("batch attention tile tokens", valid)?,
            as_u32("batch attention key offset", offset)?,
            as_u32("batch attention value offset", offset)?,
            0,
            0,
        ])
    }

    pub(super) fn shared_descriptor_words(
        shape: AttentionShape,
        rows: usize,
        reverse: bool,
    ) -> Result<AttentionDescriptorWords, BackendError> {
        if rows > 256 {
            return Err(BackendError::operation(
                "dispatch Metal shared attention",
                "one shared group supports at most 256 rows",
            ));
        }
        let base_tiles = Self::tile_words(shape, reverse)?;
        let tile_count = base_tiles.len() / 6;
        let tiles = Self::repeat_tiles(&base_tiles, shape.n_head())?;
        let groups = Self::shared_group_words(shape, rows, tile_count)?;
        let row_ids = Self::shared_row_ids(rows)?;
        Ok((tiles, groups, row_ids))
    }

    fn repeat_tiles(base: &[u32], heads: usize) -> Result<Vec<u32>, BackendError> {
        let mut tiles = Vec::new();
        tiles
            .try_reserve_exact(
                base.len()
                    .checked_mul(heads)
                    .ok_or(BackendError::SizeOverflow {
                        field: "batch attention tile descriptors",
                    })?,
            )
            .map_err(|_| {
                BackendError::operation(
                    "prepare Metal attention tiles",
                    "descriptor allocation failed",
                )
            })?;
        for _ in 0..heads {
            tiles.extend(base);
        }
        Ok(tiles)
    }

    fn shared_group_words(
        shape: AttentionShape,
        rows: usize,
        tile_count: usize,
    ) -> Result<Vec<u32>, BackendError> {
        let mut groups = Vec::new();
        groups
            .try_reserve_exact(
                shape
                    .n_head()
                    .checked_mul(6)
                    .ok_or(BackendError::SizeOverflow {
                        field: "batch attention group descriptors",
                    })?,
            )
            .map_err(|_| {
                BackendError::operation(
                    "prepare Metal attention groups",
                    "descriptor allocation failed",
                )
            })?;
        for query_head in 0..shape.n_head() {
            groups.extend([
                0,
                as_u32("batch attention group rows", rows)?,
                as_u32("batch attention query head", query_head)?,
                as_u32(
                    "batch attention KV head",
                    query_head / (shape.n_head() / shape.n_head_kv()),
                )?,
                as_u32("batch attention tile offset", query_head * tile_count)?,
                as_u32("batch attention tile count", tile_count)?,
            ]);
        }
        Ok(groups)
    }

    fn shared_row_ids(rows: usize) -> Result<Vec<u32>, BackendError> {
        (0..rows)
            .map(|row| as_u32("batch attention row", row))
            .collect()
    }

    fn prefix_tile_schedule(
        rows: &[AttentionDecodeRow<'_, MetalBuffer>],
        selected: &[usize],
        shape: AttentionShape,
        shared_end: usize,
        row_offsets: &[usize],
    ) -> Result<Vec<[u32; 6]>, BackendError> {
        let mut schedule = Self::shared_prefix_tiles(shape, shared_end, selected.len())?;
        let tail_capacity = Self::attention_tile_count(shape)?
            .checked_mul(selected.len())
            .ok_or(BackendError::SizeOverflow {
                field: "shared tail tile descriptors",
            })?;
        schedule.try_reserve(tail_capacity).map_err(|_| {
            BackendError::operation(
                "prepare Metal shared attention",
                "tail descriptor allocation failed",
            )
        })?;
        for (local, index) in selected.iter().copied().enumerate() {
            schedule.extend(Self::private_tail_tiles(
                rows,
                index,
                local,
                shape,
                shared_end,
                row_offsets[local],
            )?);
        }
        Ok(schedule)
    }

    fn shared_prefix_tiles(
        shape: AttentionShape,
        shared_end: usize,
        row_count: usize,
    ) -> Result<Vec<[u32; 6]>, BackendError> {
        let tile_count = shared_end.checked_add(ATTENTION_TILE_TOKENS - 1).ok_or(
            BackendError::SizeOverflow {
                field: "shared prefix tile count",
            },
        )? / ATTENTION_TILE_TOKENS;
        let mut tiles = Vec::new();
        tiles.try_reserve_exact(tile_count).map_err(|_| {
            BackendError::operation(
                "prepare Metal shared attention",
                "tile descriptor allocation failed",
            )
        })?;
        let mut start = 0;
        while start < shared_end {
            let valid = (shared_end - start).min(ATTENTION_TILE_TOKENS);
            tiles.push(Self::shared_prefix_tile(shape, start, valid, row_count)?);
            start = start.checked_add(valid).ok_or(BackendError::SizeOverflow {
                field: "shared tile schedule",
            })?;
        }
        Ok(tiles)
    }

    fn shared_prefix_tile(
        shape: AttentionShape,
        start: usize,
        valid: usize,
        row_count: usize,
    ) -> Result<[u32; 6], BackendError> {
        let offset = start
            .checked_mul(shape.head_dim())
            .ok_or(BackendError::SizeOverflow {
                field: "shared tile offset",
            })?;
        Ok([
            as_u32("shared tile start", start)?,
            as_u32("shared tile tokens", valid)?,
            as_u32("shared tile key offset", offset)?,
            as_u32("shared tile value offset", offset)?,
            0,
            as_u32("shared tile row count", row_count)?,
        ])
    }

    fn private_tail_tiles(
        rows: &[AttentionDecodeRow<'_, MetalBuffer>],
        index: usize,
        local: usize,
        shape: AttentionShape,
        shared_end: usize,
        row_offset: usize,
    ) -> Result<Vec<[u32; 6]>, BackendError> {
        let mapped = rows
            .get(index)
            .ok_or(BackendError::operation(
                "prepare Metal shared attention",
                "row descriptor index is outside the batch",
            ))?
            .cache
            .mapped_tokens();
        let tile_count = mapped
            .saturating_sub(shared_end)
            .checked_add(ATTENTION_TILE_TOKENS - 1)
            .ok_or(BackendError::SizeOverflow {
                field: "shared tail tile count",
            })?
            / ATTENTION_TILE_TOKENS;
        let mut tiles = Vec::new();
        tiles.try_reserve_exact(tile_count).map_err(|_| {
            BackendError::operation(
                "prepare Metal shared attention",
                "tail descriptor allocation failed",
            )
        })?;
        let mut tail = shared_end;
        while tail < mapped {
            let valid = (mapped - tail).min(ATTENTION_TILE_TOKENS);
            tiles.push(Self::private_tail_tile(
                shape, tail, valid, local, row_offset, shared_end,
            )?);
            tail = tail.checked_add(valid).ok_or(BackendError::SizeOverflow {
                field: "shared tail tile schedule",
            })?;
        }
        Ok(tiles)
    }

    fn private_tail_tile(
        shape: AttentionShape,
        tail: usize,
        valid: usize,
        local: usize,
        row_offset: usize,
        shared_end: usize,
    ) -> Result<[u32; 6], BackendError> {
        let destination =
            row_offset
                .checked_add(tail - shared_end)
                .ok_or(BackendError::SizeOverflow {
                    field: "shared tail tile offset",
                })?;
        let offset =
            destination
                .checked_mul(shape.head_dim())
                .ok_or(BackendError::SizeOverflow {
                    field: "shared tail tile elements",
                })?;
        Ok([
            as_u32("shared tail tile start", tail)?,
            as_u32("shared tail tile tokens", valid)?,
            as_u32("shared tail key offset", offset)?,
            as_u32("shared tail value offset", offset)?,
            as_u32("shared tail row offset", local)?,
            1,
        ])
    }

    pub(super) fn prefix_descriptor_words(
        rows: &[AttentionDecodeRow<'_, MetalBuffer>],
        selected: &[usize],
        shape: AttentionShape,
        shared_end: usize,
        row_offsets: &[usize],
        reverse: bool,
    ) -> Result<AttentionDescriptorWords, BackendError> {
        if selected.len() > 256 {
            return Err(BackendError::operation(
                "prepare Metal shared attention",
                "one shared group supports at most 256 rows",
            ));
        }
        let mut schedule =
            Self::prefix_tile_schedule(rows, selected, shape, shared_end, row_offsets)?;
        if reverse {
            schedule.reverse();
        }
        let tile_count = schedule.len();
        let tiles = Self::repeat_prefix_tiles(&schedule, shape.n_head())?;
        let groups = Self::prefix_groups(shape, selected.len(), tile_count)?;
        let row_ids = Self::prefix_row_ids(selected.len(), shape.n_head())?;
        Ok((tiles, groups, row_ids))
    }

    fn repeat_prefix_tiles(schedule: &[[u32; 6]], heads: usize) -> Result<Vec<u32>, BackendError> {
        let words = schedule
            .len()
            .checked_mul(heads)
            .and_then(|value| value.checked_mul(6))
            .ok_or(BackendError::SizeOverflow {
                field: "shared tile descriptors",
            })?;
        let mut tiles = Vec::new();
        tiles.try_reserve_exact(words).map_err(|_| {
            BackendError::operation(
                "prepare Metal shared attention",
                "tile descriptor allocation failed",
            )
        })?;
        for _ in 0..heads {
            for tile in schedule {
                tiles.extend(tile);
            }
        }
        Ok(tiles)
    }

    fn prefix_groups(
        shape: AttentionShape,
        rows: usize,
        tile_count: usize,
    ) -> Result<Vec<u32>, BackendError> {
        let mut groups = Vec::new();
        groups
            .try_reserve_exact(
                shape
                    .n_head()
                    .checked_mul(6)
                    .ok_or(BackendError::SizeOverflow {
                        field: "shared group descriptors",
                    })?,
            )
            .map_err(|_| {
                BackendError::operation(
                    "prepare Metal shared attention",
                    "group descriptor allocation failed",
                )
            })?;
        for query_head in 0..shape.n_head() {
            groups.extend(Self::prefix_group(shape, rows, tile_count, query_head)?);
        }
        Ok(groups)
    }

    fn prefix_group(
        shape: AttentionShape,
        rows: usize,
        tile_count: usize,
        query_head: usize,
    ) -> Result<[u32; 6], BackendError> {
        let row_offset = query_head
            .checked_mul(rows)
            .ok_or(BackendError::SizeOverflow {
                field: "shared group row offset",
            })?;
        let tile_offset = query_head
            .checked_mul(tile_count)
            .ok_or(BackendError::SizeOverflow {
                field: "shared group tile offset",
            })?;
        Ok([
            as_u32("shared group row offset", row_offset)?,
            as_u32("shared group rows", rows)?,
            as_u32("shared query head", query_head)?,
            as_u32(
                "shared KV head",
                query_head / (shape.n_head() / shape.n_head_kv()),
            )?,
            as_u32("shared group tile offset", tile_offset)?,
            as_u32("shared group tile count", tile_count)?,
        ])
    }

    fn prefix_row_ids(rows: usize, heads: usize) -> Result<Vec<u32>, BackendError> {
        let mut row_ids = Vec::new();
        row_ids
            .try_reserve_exact(rows.checked_mul(heads).ok_or(BackendError::SizeOverflow {
                field: "shared row descriptors",
            })?)
            .map_err(|_| {
                BackendError::operation(
                    "prepare Metal shared attention",
                    "row descriptor allocation failed",
                )
            })?;
        for _ in 0..heads {
            for index in 0..rows {
                row_ids.push(as_u32("shared row", index)?);
            }
        }
        Ok(row_ids)
    }
}
