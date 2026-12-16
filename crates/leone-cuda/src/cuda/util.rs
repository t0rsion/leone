use super::*;

pub(super) fn capacity(name: &'static str, expected: usize, actual: usize) -> Result<()> {
    if actual < expected {
        return Err(Error::SizeMismatch {
            name,
            expected,
            actual,
        });
    }
    Ok(())
}

pub(super) fn byte_len<T>(len: usize, field: &'static str) -> Result<usize> {
    len.checked_mul(mem::size_of::<T>())
        .ok_or(Error::SizeOverflow { field })
}

pub(super) fn mapped_buffer_sizes<T: DeviceCopy>(len: usize) -> Result<(usize, u64)> {
    if len == 0 {
        return Err(Error::Zero {
            field: "mapped host buffer length",
        });
    }
    let bytes = byte_len::<T>(len, "mapped host buffer bytes")?;
    let tracked_bytes = u64::try_from(bytes).map_err(|_| Error::SizeOverflow {
        field: "tracked mapped host buffer bytes",
    })?;
    Ok((bytes, tracked_bytes))
}

pub(super) fn checked_product(left: usize, right: usize, field: &'static str) -> Result<usize> {
    left.checked_mul(right).ok_or(Error::SizeOverflow { field })
}

pub(super) fn checked_product3(
    first: usize,
    second: usize,
    third: usize,
    field: &'static str,
) -> Result<usize> {
    first
        .checked_mul(second)
        .and_then(|value| value.checked_mul(third))
        .ok_or(Error::SizeOverflow { field })
}

pub(super) fn bytes_u64(elements: usize, element_bytes: usize) -> Result<u64> {
    elements
        .checked_mul(element_bytes)
        .and_then(|value| u64::try_from(value).ok())
        .ok_or(Error::SizeOverflow {
            field: "prefill workspace bytes",
        })
}

pub(super) fn exact_len(name: &'static str, expected: usize, actual: usize) -> Result<()> {
    if expected == actual {
        Ok(())
    } else {
        Err(Error::SizeMismatch {
            name,
            expected,
            actual,
        })
    }
}

pub(super) fn validate_positive(field: &'static str, value: f32) -> Result<()> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(Error::InvalidPositiveFloat { field, value })
    }
}

pub(super) fn same_device(left: i32, right: i32) -> Result<()> {
    if left == right {
        Ok(())
    } else {
        Err(Error::DeviceMismatch)
    }
}

pub(super) fn same_devices(device: i32, others: &[i32]) -> Result<()> {
    if others.iter().all(|other| *other == device) {
        Ok(())
    } else {
        Err(Error::DeviceMismatch)
    }
}

pub(super) fn activate_device(device: i32) -> Result<()> {
    // SAFETY: The call takes one integer device index and no pointers.
    check(unsafe { ffi::ie_cuda_set_device(device) }, "set device")
}

pub(super) fn check(code: i32, operation: &'static str) -> Result<()> {
    if code == 0 {
        return Ok(());
    }
    // SAFETY: CUDA returns a process-lifetime, null-terminated error string.
    let pointer = unsafe { ffi::ie_cuda_error_string(code) };
    let message = if pointer.is_null() {
        "unknown CUDA error".to_owned()
    } else {
        // SAFETY: The non-null pointer is a CUDA-owned, null-terminated string.
        unsafe { CStr::from_ptr(pointer) }
            .to_string_lossy()
            .into_owned()
    };
    Err(Error::Runtime {
        operation,
        code,
        message,
    })
}

pub(super) fn check_cublas(code: i32, operation: &'static str) -> Result<()> {
    if code == 0 {
        return Ok(());
    }
    // SAFETY: cuBLAS returns a process-lifetime, null-terminated status string.
    let pointer = unsafe { ffi::ie_cublaslt_error_string(code) };
    let message = if pointer.is_null() {
        "unknown cuBLASLt error".to_owned()
    } else {
        // SAFETY: The non-null pointer is library-owned and null-terminated.
        unsafe { CStr::from_ptr(pointer) }
            .to_string_lossy()
            .into_owned()
    };
    Err(Error::Runtime {
        operation,
        code,
        message,
    })
}
