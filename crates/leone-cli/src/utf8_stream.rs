#[derive(Default)]
pub(crate) struct Utf8Stream {
    pub(crate) pending: Vec<u8>,
}

impl Utf8Stream {
    pub(crate) fn push(&mut self, bytes: &[u8]) -> Vec<String> {
        self.pending.extend_from_slice(bytes);
        self.take(false)
    }

    pub(crate) fn finish(&mut self) -> Vec<String> {
        self.take(true)
    }

    fn take(&mut self, final_chunk: bool) -> Vec<String> {
        let mut output = Vec::new();
        while take_utf8_piece(&mut self.pending, final_chunk, &mut output) {}
        output
    }
}

fn take_utf8_piece(pending: &mut Vec<u8>, final_chunk: bool, output: &mut Vec<String>) -> bool {
    match std::str::from_utf8(pending) {
        Ok(text) => {
            if !text.is_empty() {
                output.push(text.to_owned());
                pending.clear();
            }
            false
        }
        Err(error) if error.valid_up_to() > 0 => {
            let count = error.valid_up_to();
            let text = String::from_utf8(pending.drain(..count).collect())
                .expect("validated UTF-8 prefix");
            output.push(text);
            true
        }
        Err(error) if error.error_len().is_some() => {
            let count = error.error_len().expect("checked above");
            pending.drain(..count);
            output.push("\u{fffd}".to_owned());
            true
        }
        Err(_) if final_chunk => {
            output.push(String::from_utf8_lossy(pending).into_owned());
            pending.clear();
            false
        }
        Err(_) => false,
    }
}
