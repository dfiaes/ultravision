use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use sha2::{Digest, Sha256};
use tokenizers::Tokenizer;
use uv_core::{
    AudioInput, DType, EMBEDDING_FULL_DIM, EMBEDDING_SEARCH_DIM, Embedder, Embedding, ImageInput,
    ModelId, ModelManager, ModelRole, RgbaImage, Space, TextInput, TextRole, UvError, VideoInput,
    model_ids, truncate_l2_normalize_and_quantize_i8,
};

use crate::manager::{ModelManagerConfig, OrtModelManager};
use crate::ort_runtime::{
    OrtSessionHandle, blake3_weighted_projection, f32_slice_to_f16_bytes, l2_normalize_in_place,
    pool_masked_hidden_state,
};
use crate::semantics::{
    SHARED_SEMANTIC_DIM, concept_activations_from_text, concept_activations_from_visual,
    extract_visual_descriptor, project_shared_semantic_subspace, visual_descriptor_from_concepts,
};

/// Mandatory prefix applied to every EmbeddingGemma 2 search query.
pub const GEMMA2_QUERY_PREFIX: &str = "task: search result | query: ";

/// Default document title used when no explicit title is provided (`"title: none | text: "`).
pub const GEMMA2_DEFAULT_DOC_TITLE: &str = "none";

/// CLIP normalization constants declared for EmbeddingGemma 2 vision (`normalize: "clip"`).
const CLIP_MEAN: [f32; 3] = [0.481_454_67, 0.457_827_5, 0.408_210_72];
const CLIP_STD: [f32; 3] = [0.268_629_55, 0.261_302_6, 0.275_777_1];
const SIGLIP_MEAN: [f32; 3] = [0.5, 0.5, 0.5];
const SIGLIP_STD: [f32; 3] = [0.5, 0.5, 0.5];
const VISION_INPUT_SIZE: usize = 224;

static TEXT_TOKENIZER_CACHE: OnceLock<Option<Tokenizer>> = OnceLock::new();

fn load_text_tokenizer(model_path: &std::path::Path) -> Option<&'static Tokenizer> {
    TEXT_TOKENIZER_CACHE
        .get_or_init(|| {
            let candidates = [
                model_path.parent().map(|p| p.join("tokenizer.json")),
                Some(PathBuf::from("models/text/tokenizer.json")),
                Some(crate::default_models_dir().join("text/tokenizer.json")),
            ];
            for cand in candidates.into_iter().flatten() {
                if cand.is_file()
                    && let Ok(tok) = Tokenizer::from_file(&cand)
                {
                    return Some(tok);
                }
            }
            None
        })
        .as_ref()
}

/// Formats an EmbeddingGemma 2 prompt with mandatory asymmetric prefixes.
///
/// - `TextRole::Query` -> `"task: search result | query: {text}"`
/// - `TextRole::Document` -> `"title: {doc} | text: {text}"` (using `"none"` if `doc_title` is empty/None)
pub fn format_gemma2_prompt(text: &str, role: TextRole, doc_title: Option<&str>) -> String {
    match role {
        TextRole::Query => format!("{GEMMA2_QUERY_PREFIX}{text}"),
        TextRole::Document => {
            let title = doc_title
                .map(str::trim)
                .filter(|t| !t.is_empty())
                .unwrap_or(GEMMA2_DEFAULT_DOC_TITLE);
            format!("title: {title} | text: {text}")
        }
    }
}

/// Combined Matryoshka output containing both the `256d int8` search vector and the full
/// `768d f32/f16` vectors used for exact re-ranking (`vec_full_blobs`).
#[derive(Clone, Debug, PartialEq)]
pub struct MatryoshkaEmbedding {
    pub search_i8: Embedding,
    pub scale_i8: f32,
    pub full_f32: Embedding,
    pub full_f16: Embedding,
}

impl MatryoshkaEmbedding {
    /// Returns a deterministic SHA-256 hex digest over the `search_i8` and `full_f16` payloads
    /// for offline smoke-test and benchmark validation.
    pub fn deterministic_digest(&self) -> String {
        let mut hasher = Sha256::new();
        hasher.update(self.search_i8.space.as_str().as_bytes());
        hasher.update(self.search_i8.model.as_str().as_bytes());
        hasher.update(&self.search_i8.data);
        hasher.update(&self.full_f16.data);
        hex::encode(hasher.finalize())
    }
}

/// EmbeddingGemma 2 multimodal `Embedder` supporting real ONNX Runtime sessions (when weights
/// are installed and SHA-256 verified) as well as hash-validated deterministic offline mode.
pub struct EmbeddingGemma2Embedder {
    manager: Arc<OrtModelManager>,
    full_dim: usize,
    search_dim: usize,
    default_doc_title: Option<String>,
}

impl std::fmt::Debug for EmbeddingGemma2Embedder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EmbeddingGemma2Embedder")
            .field("full_dim", &self.full_dim)
            .field("search_dim", &self.search_dim)
            .field("default_doc_title", &self.default_doc_title)
            .finish_non_exhaustive()
    }
}

impl Default for EmbeddingGemma2Embedder {
    fn default() -> Self {
        Self::new(Arc::new(
            OrtModelManager::new(ModelManagerConfig::default()),
        ))
    }
}

impl EmbeddingGemma2Embedder {
    pub fn new(manager: Arc<OrtModelManager>) -> Self {
        Self {
            manager,
            full_dim: EMBEDDING_FULL_DIM,
            search_dim: EMBEDDING_SEARCH_DIM,
            default_doc_title: None,
        }
    }

    pub fn with_default_doc_title(mut self, title: impl Into<String>) -> Self {
        self.default_doc_title = Some(title.into());
        self
    }

    pub fn manager(&self) -> &Arc<OrtModelManager> {
        &self.manager
    }

    /// Embeds a single text input with an explicit document title (e.g. file name) and returns
    /// both `256d int8` and `768d f32/f16` Matryoshka vectors.
    pub fn embed_text_with_title(
        &self,
        text: &str,
        role: TextRole,
        doc_title: Option<&str>,
    ) -> Result<MatryoshkaEmbedding, UvError> {
        let _guard = self.manager.acquire(ModelRole::EmbedText)?;
        let sessions = self.manager.sessions_for(ModelRole::EmbedText);
        let title = doc_title.or(self.default_doc_title.as_deref());
        let prompt = format_gemma2_prompt(text, role, title);

        let full_768 = match sessions.first() {
            Some(session) if !session.is_compact_model() => self.infer_text_onnx(session, text)?,
            _ => self.infer_text_deterministic(&prompt),
        };

        self.build_matryoshka(Space::Text, model_ids::EMBED_GEMMA2_TEXT, full_768)
    }

    /// Embeds a batch of `(doc_title, text)` documents returning full Matryoshka payloads.
    pub fn embed_documents_with_titles(
        &self,
        docs: &[(&str, &str)],
    ) -> Result<Vec<MatryoshkaEmbedding>, UvError> {
        if docs.is_empty() {
            return Ok(Vec::new());
        }
        let _guard = self.manager.acquire(ModelRole::EmbedText)?;
        let sessions = self.manager.sessions_for(ModelRole::EmbedText);
        let mut out = Vec::with_capacity(docs.len());

        for &(title, text) in docs {
            let prompt = format_gemma2_prompt(text, TextRole::Document, Some(title));
            let full_768 = match sessions.first() {
                Some(session) if !session.is_compact_model() => {
                    self.infer_text_onnx(session, text)?
                }
                _ => self.infer_text_deterministic(&prompt),
            };
            out.push(self.build_matryoshka(Space::Text, model_ids::EMBED_GEMMA2_TEXT, full_768)?);
        }
        Ok(out)
    }

    /// Embeds a batch of `TextInput` items returning full Matryoshka payloads (`256d i8` + `768d f32/f16`).
    pub fn embed_text_matryoshka(
        &self,
        batch: &[TextInput],
    ) -> Result<Vec<MatryoshkaEmbedding>, UvError> {
        if batch.is_empty() {
            return Ok(Vec::new());
        }
        let _guard = self.manager.acquire(ModelRole::EmbedText)?;
        let sessions = self.manager.sessions_for(ModelRole::EmbedText);
        let mut out = Vec::with_capacity(batch.len());

        for item in batch {
            let prompt =
                format_gemma2_prompt(&item.text, item.role, self.default_doc_title.as_deref());
            let full_768 = match sessions.first() {
                Some(session) if !session.is_compact_model() => {
                    self.infer_text_onnx(session, &item.text)?
                }
                _ => self.infer_text_deterministic(&prompt),
            };
            out.push(self.build_matryoshka(Space::Text, model_ids::EMBED_GEMMA2_TEXT, full_768)?);
        }
        Ok(out)
    }

    /// Embeds a batch of images returning full Matryoshka payloads (`256d i8` + `768d f32/f16`).
    pub fn embed_images_matryoshka(
        &self,
        batch: &[ImageInput],
    ) -> Result<Vec<MatryoshkaEmbedding>, UvError> {
        if batch.is_empty() {
            return Ok(Vec::new());
        }
        for img in batch {
            validate_rgba_image(&img.pixels)?;
        }

        let _guard = self.manager.acquire(ModelRole::EmbedVision)?;
        let sessions = self.manager.sessions_for(ModelRole::EmbedVision);
        let mut out = Vec::with_capacity(batch.len());

        // F4.12: try one ONNX call for the whole batch. The exported models may have a fixed
        // batch dimension; if the run fails we fall back to the per-image loop below, so the
        // batch never changes correctness and never increases the VRAM budget.
        if batch.len() > 1
            && let Some(session) = sessions
                .first()
                .filter(|session| !session.is_compact_model())
        {
            let images: Vec<&RgbaImage> = batch.iter().map(|img| &img.pixels).collect();
            match self.infer_images_onnx(session, &images) {
                Ok(vectors) => {
                    for full_768 in vectors {
                        out.push(self.build_matryoshka(
                            Space::Visual,
                            model_ids::EMBED_GEMMA2_VISION,
                            full_768,
                        )?);
                    }
                    return Ok(out);
                }
                Err(err) => {
                    tracing::debug!(
                        error = %err,
                        batch = batch.len(),
                        "batched image embedding failed; falling back to one image per call"
                    );
                }
            }
        }

        for img in batch {
            let full_768 = match sessions.first() {
                Some(session) if !session.is_compact_model() => {
                    self.infer_image_onnx(session, &img.pixels)?
                }
                _ => self.infer_image_deterministic(&img.pixels),
            };
            out.push(self.build_matryoshka(
                Space::Visual,
                model_ids::EMBED_GEMMA2_VISION,
                full_768,
            )?);
        }
        Ok(out)
    }

    /// Embeds a batch of mono PCM audio buffers returning full Matryoshka payloads (`256d i8` + `768d f32/f16`).
    pub fn embed_audio_matryoshka(
        &self,
        batch: &[AudioInput],
    ) -> Result<Vec<MatryoshkaEmbedding>, UvError> {
        if batch.is_empty() {
            return Ok(Vec::new());
        }
        for audio in batch {
            if audio.samples.sample_rate_hz == 0 || audio.samples.samples.is_empty() {
                return Err(UvError::InvalidInput(
                    "audio input must have non-zero sample rate and non-empty samples".to_owned(),
                ));
            }
        }

        let _guard = self.manager.acquire(ModelRole::EmbedAudio)?;
        let sessions = self.manager.sessions_for(ModelRole::EmbedAudio);
        let mut out = Vec::with_capacity(batch.len());

        for audio in batch {
            let full_768 = match sessions.first() {
                Some(session) if !session.is_compact_model() => {
                    self.infer_audio_onnx(session, &audio.samples.samples)?
                }
                _ => self.infer_audio_deterministic(
                    audio.samples.sample_rate_hz,
                    &audio.samples.samples,
                ),
            };
            out.push(self.build_matryoshka(
                Space::Audio,
                model_ids::EMBED_GEMMA2_AUDIO,
                full_768,
            )?);
        }
        Ok(out)
    }

    /// Embeds a batch of videos by mean-pooling frame embeddings in `768d` space before Matryoshka
    /// truncation and quantization.
    pub fn embed_video_matryoshka(
        &self,
        batch: &[VideoInput],
    ) -> Result<Vec<MatryoshkaEmbedding>, UvError> {
        if batch.is_empty() {
            return Ok(Vec::new());
        }
        for video in batch {
            if video.frames.is_empty() {
                return Err(UvError::InvalidInput(
                    "video input must contain at least one frame".to_owned(),
                ));
            }
            for frame in &video.frames {
                validate_rgba_image(frame)?;
            }
        }

        let _guard = self.manager.acquire(ModelRole::EmbedVision)?;
        let sessions = self.manager.sessions_for(ModelRole::EmbedVision);
        let mut out = Vec::with_capacity(batch.len());

        for video in batch {
            let mut pooled = vec![0.0_f64; self.full_dim];
            for frame in &video.frames {
                let frame_vec = match sessions.first() {
                    Some(session) if !session.is_compact_model() => {
                        self.infer_image_onnx(session, frame)?
                    }
                    _ => self.infer_image_deterministic(frame),
                };
                for (acc, &v) in pooled.iter_mut().zip(frame_vec.iter()) {
                    *acc += v as f64;
                }
            }
            let count = video.frames.len() as f64;
            let mut full_768: Vec<f32> = pooled.into_iter().map(|v| (v / count) as f32).collect();
            l2_normalize_in_place(&mut full_768)?;
            out.push(self.build_matryoshka(
                Space::Visual,
                model_ids::EMBED_GEMMA2_VISION,
                full_768,
            )?);
        }
        Ok(out)
    }

    /// Computes full 768-dimensional L2-normalized embedding for a text query (PT-BR / EN).
    pub fn embed_text_768(&self, text: &str) -> Result<Vec<f32>, UvError> {
        let _guard = self.manager.acquire(ModelRole::EmbedText)?;
        let sessions = self.manager.sessions_for(ModelRole::EmbedText);
        match sessions.first() {
            Some(session) if !session.is_compact_model() => self.infer_text_onnx(session, text),
            _ => {
                let prompt = format_gemma2_prompt(text, TextRole::Query, None);
                let mut v = self.infer_text_deterministic(&prompt);
                l2_normalize_in_place(&mut v)?;
                Ok(v)
            }
        }
    }

    /// Computes full 768-dimensional L2-normalized embedding for an image.
    pub fn embed_image_768(&self, image: &RgbaImage) -> Result<Vec<f32>, UvError> {
        validate_rgba_image(image)?;
        let _guard = self.manager.acquire(ModelRole::EmbedVision)?;
        let sessions = self.manager.sessions_for(ModelRole::EmbedVision);
        match sessions.first() {
            Some(session) if !session.is_compact_model() => self.infer_image_onnx(session, image),
            _ => {
                let mut v = self.infer_image_deterministic(image);
                l2_normalize_in_place(&mut v)?;
                Ok(v)
            }
        }
    }

    /// Computes direct cosine similarity between an image and a text description in PT-BR or EN.
    pub fn visual_text_similarity(&self, image: &RgbaImage, text: &str) -> Result<f32, UvError> {
        let v_img = self.embed_image_768(image)?;
        let v_txt = self.embed_text_768(text)?;
        uv_core::cosine_similarity_f32(&v_img, &v_txt)
    }

    fn build_matryoshka(
        &self,
        space: Space,
        model: ModelId,
        mut full_768: Vec<f32>,
    ) -> Result<MatryoshkaEmbedding, UvError> {
        if full_768.len() < self.full_dim {
            return Err(UvError::Inference(format!(
                "expected at least {} dims from EmbeddingGemma 2, got {}",
                self.full_dim,
                full_768.len()
            )));
        }
        full_768.truncate(self.full_dim);
        l2_normalize_in_place(&mut full_768)?;

        let (quantized_256, scale_i8) =
            truncate_l2_normalize_and_quantize_i8(&full_768, self.search_dim);

        let search_i8 = Embedding::from_i8(space, model, &quantized_256);
        let full_f32 = Embedding::from_f32(space, model, &full_768);
        let full_f16 = Embedding {
            space,
            model,
            dim: self.full_dim,
            dtype: DType::F16,
            data: f32_slice_to_f16_bytes(&full_768),
        };

        Ok(MatryoshkaEmbedding {
            search_i8,
            scale_i8,
            full_f32,
            full_f16,
        })
    }

    fn infer_text_onnx(&self, session: &OrtSessionHandle, text: &str) -> Result<Vec<f32>, UvError> {
        let (input_ids, attention_mask) =
            if let Some(tokenizer) = load_text_tokenizer(session.model_path()) {
                let lower_text = text.to_lowercase();
                let encoding = tokenizer.encode(lower_text.as_str(), true).map_err(|e| {
                    UvError::Inference(format!("text tokenizer encode failed: {e}"))
                })?;
                const SIGLIP_MAX_LEN: usize = 64;
                let raw_ids = encoding.get_ids();
                let raw_mask = encoding.get_attention_mask();
                let take = raw_ids.len().min(SIGLIP_MAX_LEN);
                let mut ids = Vec::with_capacity(SIGLIP_MAX_LEN);
                let mut mask = Vec::with_capacity(SIGLIP_MAX_LEN);
                for (i, &id) in raw_ids.iter().take(take).enumerate() {
                    ids.push(i64::from(id));
                    mask.push(i64::from(raw_mask.get(i).copied().unwrap_or(1)));
                }
                while ids.len() < SIGLIP_MAX_LEN {
                    ids.push(0_i64);
                    mask.push(0_i64);
                }
                (ids, mask)
            } else {
                let max_len = 512usize;
                let mut ids = Vec::with_capacity(text.len().min(max_len) + 2);
                ids.push(1_i64);
                for &b in text.as_bytes().iter().take(max_len - 2) {
                    ids.push(i64::from(b) + 3);
                }
                ids.push(2_i64);
                let mask = vec![1_i64; ids.len()];
                (ids, mask)
            };

        let seq_len = input_ids.len();
        let in_names = session.input_names();
        let out_names = session.output_names();
        let out_idx = out_names
            .iter()
            .position(|n| n == "pooler_output" || n == "text_embeds")
            .unwrap_or(if out_names.len() >= 2 { 1 } else { 0 });

        let (shape, raw) = if in_names.len() <= 1 {
            session.run_i64_output(&[1, seq_len], &input_ids, out_idx)?
        } else {
            session.run_i64_pair_output(&[1, seq_len], &input_ids, &attention_mask, out_idx)?
        };

        if shape.len() == 2 && shape[1] as usize == self.full_dim {
            let mut vec768 = raw[..self.full_dim].to_vec();
            l2_normalize_in_place(&mut vec768)?;
            return Ok(vec768);
        }

        pool_masked_hidden_state(&shape, &raw, self.full_dim, Some(&attention_mask))
    }

    fn infer_image_onnx(
        &self,
        session: &OrtSessionHandle,
        image: &RgbaImage,
    ) -> Result<Vec<f32>, UvError> {
        let nchw = preprocess_siglip_224(image);
        let out_names = session.output_names();
        let out_idx = out_names
            .iter()
            .position(|n| n == "pooler_output" || n == "image_embeds")
            .unwrap_or(if out_names.len() >= 2 { 1 } else { 0 });
        let (shape, raw) = session.run_f32_output(
            &[1, 3, VISION_INPUT_SIZE, VISION_INPUT_SIZE],
            &nchw,
            out_idx,
        )?;

        if shape.len() == 2 && shape[1] as usize == self.full_dim {
            let mut vec768 = raw[..self.full_dim].to_vec();
            l2_normalize_in_place(&mut vec768)?;
            return Ok(vec768);
        }

        pool_masked_hidden_state(&shape, &raw, self.full_dim, None)
    }

    fn infer_images_onnx(
        &self,
        session: &OrtSessionHandle,
        images: &[&RgbaImage],
    ) -> Result<Vec<Vec<f32>>, UvError> {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        let n = images.len();
        let mut batch = Vec::with_capacity(n * 3 * VISION_INPUT_SIZE * VISION_INPUT_SIZE);
        for image in images {
            batch.extend_from_slice(&preprocess_siglip_224(image));
        }
        let out_names = session.output_names();
        let out_idx = out_names
            .iter()
            .position(|name| name == "pooler_output" || name == "image_embeds")
            .unwrap_or(if out_names.len() >= 2 { 1 } else { 0 });
        let (shape, raw) = session.run_f32_output(
            &[n, 3, VISION_INPUT_SIZE, VISION_INPUT_SIZE],
            &batch,
            out_idx,
        )?;
        if shape.len() != 2
            || usize::try_from(shape[0]).ok() != Some(n)
            || usize::try_from(shape[1]).ok() != Some(self.full_dim)
        {
            return Err(UvError::Inference(format!(
                "batch image embedding returned unexpected shape {shape:?} (expected [{n}, {}])",
                self.full_dim
            )));
        }
        let mut out = Vec::with_capacity(n);
        for index in 0..n {
            let start = index * self.full_dim;
            let mut vector = raw[start..start + self.full_dim].to_vec();
            l2_normalize_in_place(&mut vector)?;
            out.push(vector);
        }
        Ok(out)
    }

    fn infer_audio_onnx(
        &self,
        session: &OrtSessionHandle,
        samples: &[f32],
    ) -> Result<Vec<f32>, UvError> {
        let (shape, raw) = session.run_f32(&[1, samples.len()], samples)?;
        pool_hidden_output(&shape, &raw, self.full_dim)
    }

    fn infer_text_deterministic(&self, formatted_prompt: &str) -> Vec<f32> {
        let (prefix, body) = formatted_prompt
            .split_once("| ")
            .unwrap_or(("", formatted_prompt));

        let concepts = concept_activations_from_text(body);
        let expected_desc = visual_descriptor_from_concepts(&concepts);
        let shared_224 = project_shared_semantic_subspace(&expected_desc, &concepts, Some(body));

        let normalized = formatted_prompt.to_lowercase();
        let bytes = normalized.as_bytes();
        let mut features: Vec<(&[u8], f32)> = Vec::new();
        features.push((formatted_prompt.as_bytes(), 2.5));
        if !prefix.is_empty() {
            features.push((prefix.as_bytes(), 2.0));
        }
        features.push((body.as_bytes(), 1.25));
        if bytes.len() >= 3 {
            for window in bytes.windows(3).take(128) {
                features.push((window, 0.15));
            }
        }

        let res_dim = self.search_dim.saturating_sub(SHARED_SEMANTIC_DIM);
        let residual_32 = if res_dim > 0 {
            blake3_weighted_projection("uv.gemma2.text.res256.v2", &features, res_dim)
        } else {
            Vec::new()
        };

        let tower_dim = self.full_dim.saturating_sub(self.search_dim);
        let tower_512 = if tower_dim > 0 {
            blake3_weighted_projection("uv.gemma2.text.tower.v2", &features, tower_dim)
        } else {
            Vec::new()
        };

        assemble_hierarchical_embedding(
            self.full_dim,
            self.search_dim,
            &shared_224,
            &residual_32,
            &tower_512,
        )
    }

    fn infer_image_deterministic(&self, image: &RgbaImage) -> Vec<f32> {
        let desc = extract_visual_descriptor(image);
        let concepts = concept_activations_from_visual(&desc);
        let shared_224 = project_shared_semantic_subspace(&desc, &concepts, None);

        let mut grid = [0u8; 8 * 8 * 3];
        let w = image.width as usize;
        let h = image.height as usize;
        for gy in 0..8usize {
            let sy = (gy * h) / 8;
            for gx in 0..8usize {
                let sx = (gx * w) / 8;
                let idx = (sy * w + sx) * 4;
                let dst = (gy * 8 + gx) * 3;
                grid[dst] = image.data[idx];
                grid[dst + 1] = image.data[idx + 1];
                grid[dst + 2] = image.data[idx + 2];
            }
        }

        let dims_bytes = [image.width.to_le_bytes(), image.height.to_le_bytes()].concat();
        let mut desc_bytes = Vec::with_capacity(desc.len() * 4);
        for &v in &desc {
            desc_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let sample_step = (image.data.len() / 4096).max(1);
        let mut sampled_pixels = Vec::with_capacity(4096);
        for &b in image.data.iter().step_by(sample_step).take(4096) {
            sampled_pixels.push(b);
        }

        let vis_feats: &[(&[u8], f32)] = &[
            (&desc_bytes, 2.0),
            (&grid, 1.5),
            (&dims_bytes, 0.25),
            (&sampled_pixels, 1.0),
        ];

        let res_dim = self.search_dim.saturating_sub(SHARED_SEMANTIC_DIM);
        let residual_32 = if res_dim > 0 {
            blake3_weighted_projection("uv.gemma2.vision.res256.v2", vis_feats, res_dim)
        } else {
            Vec::new()
        };
        let tower_dim = self.full_dim.saturating_sub(self.search_dim);
        let tower_512 = if tower_dim > 0 {
            blake3_weighted_projection("uv.gemma2.vision.tower.v2", vis_feats, tower_dim)
        } else {
            Vec::new()
        };

        assemble_hierarchical_embedding(
            self.full_dim,
            self.search_dim,
            &shared_224,
            &residual_32,
            &tower_512,
        )
    }

    fn infer_audio_deterministic(&self, sample_rate_hz: u32, samples: &[f32]) -> Vec<f32> {
        let mut envelope = [0u8; 16];
        let chunk_len = (samples.len() / 16).max(1);
        let mut total_energy = 0.0_f64;
        let mut zero_crossings = 0usize;
        let mut prev = 0.0_f32;
        for (idx, &s) in samples.iter().enumerate() {
            total_energy += (s as f64) * (s as f64);
            if idx > 0 && ((s >= 0.0 && prev < 0.0) || (s < 0.0 && prev >= 0.0)) {
                zero_crossings += 1;
            }
            prev = s;
        }
        for (i, slot) in envelope.iter_mut().enumerate() {
            let start = i * chunk_len;
            if start >= samples.len() {
                break;
            }
            let end = ((i + 1) * chunk_len).min(samples.len());
            let rms = (samples[start..end]
                .iter()
                .map(|&s| (s as f64) * (s as f64))
                .sum::<f64>()
                / ((end - start) as f64))
                .sqrt();
            *slot = (rms.clamp(0.0, 1.0) * 255.0).round() as u8;
        }

        let rms_all = (total_energy / (samples.len().max(1) as f64)).sqrt() as f32;
        let zcr_hz = ((zero_crossings as f32) * (sample_rate_hz as f32))
            / (2.0 * (samples.len().max(1) as f32));
        let mut audio_concepts = vec![0.0_f32; crate::semantics::SEMANTIC_CONCEPTS.len()];
        if let Some(pos) = crate::semantics::SEMANTIC_CONCEPTS
            .iter()
            .position(|c| c.id == "speech_meeting")
            && rms_all > 0.02
        {
            let speech_score = if (80.0..=3500.0).contains(&zcr_hz) {
                0.85
            } else {
                0.45
            };
            audio_concepts[pos] = speech_score;
        }
        if let Some(pos) = crate::semantics::SEMANTIC_CONCEPTS
            .iter()
            .position(|c| c.id == "music_audio")
            && zcr_hz > 250.0
            && rms_all > 0.05
        {
            audio_concepts[pos] = 0.65;
        }
        let desc = visual_descriptor_from_concepts(&audio_concepts);
        let shared_224 = project_shared_semantic_subspace(&desc, &audio_concepts, None);

        let mut sample_bytes = Vec::with_capacity(samples.len().min(4096) * 4);
        let step = (samples.len() / 4096).max(1);
        for &s in samples.iter().step_by(step).take(4096) {
            sample_bytes.extend_from_slice(&s.to_le_bytes());
        }
        let sr_bytes = sample_rate_hz.to_le_bytes();
        let aud_feats: &[(&[u8], f32)] =
            &[(&envelope, 1.5), (&sr_bytes, 0.25), (&sample_bytes, 2.0)];

        let res_dim = self.search_dim.saturating_sub(SHARED_SEMANTIC_DIM);
        let residual_32 = if res_dim > 0 {
            blake3_weighted_projection("uv.gemma2.audio.res256.v2", aud_feats, res_dim)
        } else {
            Vec::new()
        };
        let tower_dim = self.full_dim.saturating_sub(self.search_dim);
        let tower_512 = if tower_dim > 0 {
            blake3_weighted_projection("uv.gemma2.audio.tower.v2", aud_feats, tower_dim)
        } else {
            Vec::new()
        };

        assemble_hierarchical_embedding(
            self.full_dim,
            self.search_dim,
            &shared_224,
            &residual_32,
            &tower_512,
        )
    }
}

impl Embedder for EmbeddingGemma2Embedder {
    fn model_id(&self) -> ModelId {
        model_ids::EMBED_GEMMA2_TEXT
    }

    fn dim(&self) -> usize {
        self.search_dim
    }

    fn embed_text(&self, batch: &[TextInput]) -> Result<Vec<Embedding>, UvError> {
        self.embed_text_matryoshka(batch)
            .map(|items| items.into_iter().map(|m| m.search_i8).collect())
    }

    fn embed_images(&self, batch: &[ImageInput]) -> Result<Vec<Embedding>, UvError> {
        self.embed_images_matryoshka(batch)
            .map(|items| items.into_iter().map(|m| m.search_i8).collect())
    }

    fn embed_audio(&self, batch: &[AudioInput]) -> Result<Vec<Embedding>, UvError> {
        self.embed_audio_matryoshka(batch)
            .map(|items| items.into_iter().map(|m| m.search_i8).collect())
    }

    fn embed_video(&self, batch: &[VideoInput]) -> Result<Vec<Embedding>, UvError> {
        self.embed_video_matryoshka(batch)
            .map(|items| items.into_iter().map(|m| m.search_i8).collect())
    }
}

pub(crate) fn validate_rgba_image(img: &RgbaImage) -> Result<(), UvError> {
    if img.width == 0 || img.height == 0 {
        return Err(UvError::InvalidInput(
            "image width and height must be positive".to_owned(),
        ));
    }
    let expected = (img.width as usize)
        .checked_mul(img.height as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| UvError::InvalidInput("image dimensions overflow".to_owned()))?;
    if img.data.len() != expected {
        return Err(UvError::InvalidInput(format!(
            "RGBA image byte length {} does not match {}x{}x4 ({expected})",
            img.data.len(),
            img.width,
            img.height
        )));
    }
    Ok(())
}

fn preprocess_siglip_224(image: &RgbaImage) -> Vec<f32> {
    preprocess_normalized_224(image, SIGLIP_MEAN, SIGLIP_STD)
}

#[allow(dead_code)]
fn preprocess_clip_224(image: &RgbaImage) -> Vec<f32> {
    preprocess_normalized_224(image, CLIP_MEAN, CLIP_STD)
}

fn preprocess_normalized_224(image: &RgbaImage, mean: [f32; 3], std: [f32; 3]) -> Vec<f32> {
    let plane = VISION_INPUT_SIZE * VISION_INPUT_SIZE;
    let mut out = vec![0.0_f32; 3 * plane];
    let w = image.width as usize;
    let h = image.height as usize;

    if w == 0 || h == 0 {
        return out;
    }

    // Antialiased resampling: on reduction each output pixel is the area-weighted mean of every
    // source pixel it covers (box filter) instead of a point sample. This removes the
    // moiré/aliasing of the old 2x2 bilinear point sampling on large photos
    // (e.g. 448x448 -> 224x224) and is deterministic for a fixed input.
    let x_taps = resample_taps(w, VISION_INPUT_SIZE);
    let y_taps = resample_taps(h, VISION_INPUT_SIZE);

    for (dy, y_row) in y_taps.iter().enumerate() {
        for (dx, x_row) in x_taps.iter().enumerate() {
            let dst = dy * VISION_INPUT_SIZE + dx;
            let mut acc = [0.0_f32; 3];
            for &(sy, wy) in y_row {
                let row_base = sy * w;
                for &(sx, wx) in x_row {
                    let weight = wy * wx;
                    let idx = (row_base + sx) * 4;
                    for (channel, value) in acc.iter_mut().enumerate() {
                        *value += weight * image.data[idx + channel] as f32;
                    }
                }
            }
            for (channel, value) in acc.iter().enumerate() {
                let norm = value / 255.0;
                out[channel * plane + dst] = (norm - mean[channel]) / std[channel];
            }
        }
    }
    out
}

/// Builds normalized resampling taps from `src` samples to `dst` samples.
///
/// - Downscale (`scale >= 1`): exact area-average (box) filter. Every output pixel is the mean
///   of the source area it covers, which is the antialiasing reduction SigLIP preprocessing
///   needs and keeps flat/checkerboard regions unbiased even at the borders.
/// - Upscale (`scale < 1`): plain bilinear (triangle) interpolation.
///
/// Weights are normalized to sum to `1.0` for every output sample.
fn resample_taps(src: usize, dst: usize) -> Vec<Vec<(usize, f32)>> {
    let scale = src as f32 / dst as f32;
    let mut taps = Vec::with_capacity(dst);

    if scale >= 1.0 {
        for d in 0..dst {
            let start = d as f32 * scale;
            let end = (d + 1) as f32 * scale;
            let span = end - start;
            let first = start.floor() as isize;
            let last = (end.ceil() as isize - 1).max(first);
            let mut row: Vec<(usize, f32)> = Vec::new();
            for s in first..=last {
                if s < 0 || s >= src as isize {
                    continue;
                }
                let overlap =
                    (end.min(s as f32 + 1.0) - start.max(s as f32)).clamp(0.0, span.max(0.0));
                if overlap > 0.0 {
                    row.push((s as usize, overlap / span));
                }
            }
            if row.is_empty() {
                let clamped = (start.floor() as isize).clamp(0, src as isize - 1) as usize;
                row.push((clamped, 1.0));
            }
            taps.push(row);
        }
        return taps;
    }

    for d in 0..dst {
        let center = (d as f32 + 0.5) * scale - 0.5;
        let base = center.floor();
        let mut row: Vec<(usize, f32)> = Vec::new();
        let mut total = 0.0_f32;
        for offset in 0..=1 {
            let s = base + offset as f32;
            let weight = 1.0 - (s - center).abs();
            if weight <= 0.0 {
                continue;
            }
            let clamped = (s as isize).clamp(0, src as isize - 1) as usize;
            row.push((clamped, weight));
            total += weight;
        }
        if total <= f32::EPSILON {
            let clamped = (center.round() as isize).clamp(0, src as isize - 1) as usize;
            row.clear();
            row.push((clamped, 1.0));
        } else {
            for (_, weight) in row.iter_mut() {
                *weight /= total;
            }
        }
        taps.push(row);
    }

    taps
}

fn pool_hidden_output(shape: &[i64], raw: &[f32], dim: usize) -> Result<Vec<f32>, UvError> {
    if raw.len() < dim {
        return Err(UvError::Inference(format!(
            "ONNX output has {} elements, expected at least {dim}",
            raw.len()
        )));
    }

    if shape.len() == 3 && shape[0] >= 1 && shape[1] > 0 && shape[2] as usize == dim {
        let tokens = shape[1] as usize;
        let mut pooled = vec![0.0_f64; dim];
        for t in 0..tokens {
            let row = &raw[t * dim..(t + 1) * dim];
            for (acc, &v) in pooled.iter_mut().zip(row.iter()) {
                *acc += v as f64;
            }
        }
        let inv = 1.0 / (tokens as f64);
        return Ok(pooled.into_iter().map(|v| (v * inv) as f32).collect());
    }

    Ok(raw[..dim].to_vec())
}

fn assemble_hierarchical_embedding(
    full_dim: usize,
    search_dim: usize,
    shared: &[f32],
    residual: &[f32],
    tower: &[f32],
) -> Vec<f32> {
    let mut out = vec![0.0_f32; full_dim];
    let shared_len = shared.len().min(search_dim).min(full_dim);
    for i in 0..shared_len {
        out[i] = shared[i] * 0.72;
    }

    let res_start = shared_len;
    let res_end = search_dim.min(full_dim);
    for (idx, dst) in out[res_start..res_end].iter_mut().enumerate() {
        if let Some(&v) = residual.get(idx) {
            *dst = v * 0.15;
        }
    }

    let tower_start = search_dim.min(full_dim);
    for (idx, dst) in out[tower_start..].iter_mut().enumerate() {
        if let Some(&v) = tower.get(idx) {
            *dst = v * 0.677;
        }
    }

    let _ = l2_normalize_in_place(&mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn checkerboard(size: u32) -> RgbaImage {
        let mut data = Vec::with_capacity((size * size * 4) as usize);
        for y in 0..size {
            for x in 0..size {
                let value = if (x + y) % 2 == 0 { 0 } else { 255 };
                data.extend_from_slice(&[value, value, value, 255]);
            }
        }
        RgbaImage {
            width: size,
            height: size,
            data,
        }
    }

    fn solid(size: u32, value: u8) -> RgbaImage {
        let mut data = Vec::with_capacity((size * size * 4) as usize);
        for _ in 0..(size * size) {
            data.extend_from_slice(&[value, value, value, 255]);
        }
        RgbaImage {
            width: size,
            height: size,
            data,
        }
    }

    #[test]
    fn siglip_preprocess_downscales_checkerboard_to_area_mean_without_aliasing() {
        // 448x448 -> 224x224 is an exact 2x reduction: every output pixel must be the mean of
        // the 2x2 source area (0.5 for a black/white checkerboard), not a point sample.
        let out = preprocess_siglip_224(&checkerboard(448));
        let plane = VISION_INPUT_SIZE * VISION_INPUT_SIZE;
        assert_eq!(out.len(), 3 * plane);

        for channel in 0..3 {
            for (index, &value) in out[channel * plane..(channel + 1) * plane]
                .iter()
                .enumerate()
            {
                assert!(
                    value.abs() < 1e-4,
                    "pixel {index} channel {channel} = {value}; checkerboard must average to the neutral mean"
                );
            }
        }

        // Deterministic: the same input always produces byte-identical tensors.
        let again = preprocess_siglip_224(&checkerboard(448));
        assert_eq!(out, again);
    }

    #[test]
    fn siglip_preprocess_preserves_solid_colors_and_edge_clamping() {
        let out = preprocess_siglip_224(&solid(100, 200));
        let expected = (200.0_f32 / 255.0 - SIGLIP_MEAN[0]) / SIGLIP_STD[0];
        let plane = VISION_INPUT_SIZE * VISION_INPUT_SIZE;
        for &value in &out[..plane] {
            assert!(
                (value - expected).abs() < 1e-4,
                "solid color must stay uniform after antialiased resampling: {value} vs {expected}"
            );
        }
    }

    #[test]
    fn resample_taps_are_normalized_and_cover_the_reduction_area() {
        let taps = resample_taps(448, 224);
        assert_eq!(taps.len(), 224);
        for row in &taps {
            let total: f32 = row.iter().map(|(_, weight)| *weight).sum();
            assert!((total - 1.0).abs() < 1e-5, "taps must sum to 1: {total}");
            assert!(
                row.len() >= 2,
                "2x reduction must average at least two source samples"
            );
        }

        // Upscale still produces valid, normalized bilinear taps.
        for row in &resample_taps(112, 224) {
            let total: f32 = row.iter().map(|(_, weight)| *weight).sum();
            assert!((total - 1.0).abs() < 1e-5);
        }
    }
}
