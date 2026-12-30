//! CPU backend: runs `model.int8.onnx` with ONNX Runtime.

use std::sync::Mutex;

use ort::session::Session;
use ort::value::Tensor;

use super::{scan_chunks, Detection, EncodedChunk, NerBackend, NerError, NerModelBundle, WordPieceTokenizer};

pub struct OnnxNerBackend {
    tokenizer: WordPieceTokenizer,
    labels: Vec<String>,
    session: Mutex<Session>,
}

fn runtime_error(err: impl std::fmt::Display) -> NerError {
    NerError::OnnxRuntime(err.to_string())
}

impl OnnxNerBackend {
    pub fn load(bundle: &NerModelBundle) -> Result<Self, NerError> {
        let tokenizer = WordPieceTokenizer::from_file(&bundle.tokenizer_path)?;
        let environment = ort::init().build().map_err(runtime_error)?;
        let session = Session::builder(&environment)
            .map_err(runtime_error)?
            .commit_from_file(&bundle.model_path)
            .map_err(runtime_error)?;
        Ok(Self {
            tokenizer,
            labels: bundle.labels.clone(),
            session: Mutex::new(session),
        })
    }

    /// Returns the highest-scoring label index for every input token.
    fn predict(&self, chunk: &EncodedChunk) -> Result<Vec<usize>, NerError> {
        let shape = [1, chunk.input_ids.len()];
        let ids = Tensor::from_array((shape, chunk.input_ids.clone())).map_err(runtime_error)?;
        let mask =
            Tensor::from_array((shape, chunk.attention_mask.clone())).map_err(runtime_error)?;

        let mut session = self.session.lock().map_err(runtime_error)?;
        let outputs = session
            .run(ort::inputs!["input_ids" => ids, "attention_mask" => mask])
            .map_err(runtime_error)?;
        let (_, logits) = outputs["logits"]
            .try_extract_tensor::<f32>()
            .map_err(runtime_error)?;

        Ok(logits
            .chunks_exact(self.labels.len())
            .map(|scores| {
                scores
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map_or(0, |(i, _)| i)
            })
            .collect())
    }
}

impl NerBackend for OnnxNerBackend {
    fn scan(&self, text: &str) -> Vec<Detection> {
        scan_chunks(text, &self.tokenizer, &self.labels, |chunk| self.predict(chunk))
    }
}
