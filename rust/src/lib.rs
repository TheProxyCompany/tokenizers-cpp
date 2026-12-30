// A simple C wrapper of tokenzier library
use ahash::AHashMap as HashMap;
use serde_json::Value;
use std::ffi::{c_char, CString};
use std::str::FromStr;
use tokenizers::AddedToken;
use tokenizers::models::bpe::BPE;
use tokenizers::normalizers::{
    Lowercase, NormalizerWrapper, Replace, Sequence, Strip, StripAccents, NFD, NFKC,
};
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::tokenizer::{NormalizedString, Normalizer, Tokenizer};

pub struct TokenizerWrapper {
    tokenizer: Tokenizer,
    decode_str: String,
    id_to_token_result: String,
}

pub type Vocab = HashMap<String, u32>;
pub type Merges = Vec<(String, String)>;

#[repr(C)]
pub struct TokenizerEncodeResult {
    token_ids: *mut u32,
    len: usize,
}

impl TokenizerWrapper {
    pub fn from_str(json: &str) -> TokenizerWrapper {
        TokenizerWrapper {
            tokenizer: Tokenizer::from_str(json).unwrap().into(),
            decode_str: String::new(),
            id_to_token_result: String::new(),
        }
    }

    pub fn byte_level_bpe_from_str(
        vocab: &str,
        merges: &str,
        added_tokens: &str,
    ) -> TokenizerWrapper {
        let vocab_json: Value = serde_json::from_str(vocab).unwrap();
        let added_tokens_json: Value = serde_json::from_str(added_tokens).unwrap();
        let mut vocab = HashMap::default();
        match vocab_json {
            Value::Object(m) => {
                for (token, id) in m {
                    if let Value::Number(id) = id {
                        let id = id.as_u64().unwrap() as u32;
                        vocab.insert(token, id);
                    }
                }
            }
            _ => panic!("Invalid vocab.json file."),
        };
        let mut added_tokens = Vec::new();
        match added_tokens_json {
            Value::Object(m) => {
                for (token_or_id, value) in m {
                    match value {
                        Value::Number(id) => {
                            let id = id.as_u64().unwrap() as u32;
                            vocab.insert(token_or_id.clone(), id);
                            added_tokens.push(AddedToken::from(token_or_id, true));
                        }
                        Value::Object(token_config) => {
                            let id = token_or_id.parse::<u32>().unwrap();
                            let content = token_config
                                .get("content")
                                .and_then(|value| value.as_str())
                                .unwrap()
                                .to_string();
                            let special = token_config
                                .get("special")
                                .and_then(|value| value.as_bool())
                                .unwrap_or(true);
                            let token = AddedToken::from(content.clone(), special)
                                .single_word(
                                    token_config
                                        .get("single_word")
                                        .and_then(|value| value.as_bool())
                                        .unwrap_or(false),
                                )
                                .lstrip(
                                    token_config
                                        .get("lstrip")
                                        .and_then(|value| value.as_bool())
                                        .unwrap_or(false),
                                )
                                .rstrip(
                                    token_config
                                        .get("rstrip")
                                        .and_then(|value| value.as_bool())
                                        .unwrap_or(false),
                                )
                                .normalized(
                                    token_config
                                        .get("normalized")
                                        .and_then(|value| value.as_bool())
                                        .unwrap_or(!special),
                                );
                            vocab.insert(content, id);
                            added_tokens.push(token);
                        }
                        _ => {}
                    }
                }
            }
            _ => panic!("Invalid added_tokens.json file."),
        }

        let merges = merges
            .lines()
            .filter(|line| !line.starts_with("#version"))
            .map(|line| {
                let parts = line.split(' ').collect::<Vec<_>>();
                if parts.len() != 2 {
                    panic!("Invalid merges.txt file.")
                }
                return (parts[0].to_string(), parts[1].to_string()); // Add the `return` keyword here
            })
            .collect::<Vec<(String, String)>>();
        let byte_level = ByteLevel::new(
            /*add_prefix_space=*/ false, /*trim_offsets=*/ false,
            /*use_regex=*/ false,
        );
        let mut tokenizer = Tokenizer::new(BPE::new(vocab, merges));
        tokenizer
            .with_pre_tokenizer(Some(byte_level))
            .with_decoder(Some(byte_level));
        tokenizer.add_special_tokens(&added_tokens);
        TokenizerWrapper {
            tokenizer: tokenizer,
            decode_str: String::new(),
            id_to_token_result: String::new(),
        }
    }

    pub fn encode(&mut self, text: &str, add_special_tokens: bool) -> Vec<u32> {
        let encoded = self.tokenizer.encode(text, add_special_tokens).unwrap();
        return encoded.get_ids().to_vec();
    }

    pub fn encode_batch(&mut self, texts: Vec<&str>, add_special_tokens: bool) -> Vec<Vec<u32>> {
        let results = self.tokenizer.encode_batch(texts, add_special_tokens).unwrap()
            .into_iter()
            .map(|encoded| encoded.get_ids().to_vec())
            .collect::<Vec<Vec<u32>>>();
        return results;
    }

    pub fn decode(&mut self, ids: &[u32], skip_special_tokens: bool) {
        self.decode_str = self.tokenizer.decode(ids, skip_special_tokens).unwrap();
    }
}

#[no_mangle]
extern "C" fn tokenizers_new_from_str(input_cstr: *const u8, len: usize) -> *mut TokenizerWrapper {
    unsafe {
        let json = &String::from_utf8_lossy(std::slice::from_raw_parts(input_cstr, len));
        return Box::into_raw(Box::new(TokenizerWrapper::from_str(json)));
    }
}

#[no_mangle]
extern "C" fn byte_level_bpe_tokenizers_new_from_str(
    input_vocab_str: *const u8,
    len_vocab: usize,
    input_merges_str: *const u8,
    len_merges: usize,
    input_added_tokens_str: *const u8,
    len_added_tokens: usize,
) -> *mut TokenizerWrapper {
    unsafe {
        let vocab =
            &String::from_utf8_lossy(std::slice::from_raw_parts(input_vocab_str, len_vocab));
        let merges =
            &String::from_utf8_lossy(std::slice::from_raw_parts(input_merges_str, len_merges));
        let added_tokens = &String::from_utf8_lossy(std::slice::from_raw_parts(
            input_added_tokens_str,
            len_added_tokens,
        ));
        return Box::into_raw(Box::new(TokenizerWrapper::byte_level_bpe_from_str(
            vocab,
            merges,
            added_tokens,
        )));
    }
}

#[no_mangle]
extern "C" fn tokenizers_encode(
    handle: *mut TokenizerWrapper,
    input_cstr: *const u8,
    len: usize,
    add_special_tokens: i32,
    out_result: *mut TokenizerEncodeResult,
) {
    unsafe {
        let input_data = std::str::from_utf8(std::slice::from_raw_parts(input_cstr, len)).unwrap();
        let encoded = (*handle).encode(input_data, add_special_tokens != 0);
        let len = encoded.len();
        *out_result = TokenizerEncodeResult {
            token_ids: Box::into_raw(encoded.into_boxed_slice()) as *mut u32,
            len: len,
        };
    }
}

#[no_mangle]
extern "C" fn tokenizers_encode_batch(
    handle: *mut TokenizerWrapper,
    input_cstr: *const *const u8,
    input_len: *const usize,
    num_seqs: usize,
    add_special_tokens: i32,
    out_result: *mut TokenizerEncodeResult,
) {
    unsafe {
        let input_data = (0..num_seqs)
            .map(|i| {
                std::str::from_utf8(std::slice::from_raw_parts(*input_cstr.offset(i as isize), *input_len.offset(i as isize))).unwrap()
            })
            .collect::<Vec<&str>>();
        let encoded_batch = (*handle).encode_batch(input_data, add_special_tokens != 0);
        for (i, encoded) in encoded_batch.into_iter().enumerate() {
            let len = encoded.len();
            let result = TokenizerEncodeResult {
                token_ids: Box::into_raw(encoded.into_boxed_slice()) as *mut u32,
                len: len,
            };
            *out_result.offset(i as isize) = result;
        }
    }
}

#[no_mangle]
extern "C" fn tokenizers_free_encode_results(results: *mut TokenizerEncodeResult, num_seqs: usize) {
    unsafe {
        let slice = std::slice::from_raw_parts_mut(results, num_seqs);
        for result in &mut *slice {
            drop(Box::from_raw(std::slice::from_raw_parts_mut(result.token_ids, result.len)));
        }
    }
}

#[no_mangle]
extern "C" fn tokenizers_decode(
    handle: *mut TokenizerWrapper,
    input_ids: *const u32,
    len: usize,
    skip_special_tokens: i32,
) {
    unsafe {
        let input_data = std::slice::from_raw_parts(input_ids, len);
        (*handle).decode(input_data, skip_special_tokens != 0);
    }
}

#[no_mangle]
pub extern "C" fn tokenizers_encode_threadsafe(
    handle: *mut TokenizerWrapper,
    input_cstr: *const u8,
    len: usize,
    add_special_tokens: i32,
    out_result: *mut TokenizerEncodeResult,
) {
    unsafe {
        let input_data = std::str::from_utf8(std::slice::from_raw_parts(input_cstr, len)).unwrap();
        match (*handle)
            .tokenizer
            .encode(input_data, add_special_tokens != 0)
        {
            Ok(encoded) => {
                let ids = encoded.get_ids().to_vec();
                let len = ids.len();
                *out_result = TokenizerEncodeResult {
                    token_ids: Box::into_raw(ids.into_boxed_slice()) as *mut u32,
                    len,
                };
            }
            Err(_) => {
                *out_result = TokenizerEncodeResult {
                    token_ids: std::ptr::null_mut(),
                    len: 0,
                };
            }
        }
    }
}

#[no_mangle]
pub extern "C" fn tokenizers_decode_threadsafe(
    handle: *mut TokenizerWrapper,
    input_ids: *const u32,
    len: usize,
    skip_special_tokens: i32,
) -> *mut c_char {
    unsafe {
        let ids = std::slice::from_raw_parts(input_ids, len);
        match (*handle)
            .tokenizer
            .decode(ids, skip_special_tokens != 0)
        {
            Ok(decoded) => CString::new(decoded)
                .map(|cstr| cstr.into_raw())
                .unwrap_or_else(|_| CString::new("").unwrap().into_raw()),
            Err(_) => CString::new("").unwrap().into_raw(),
        }
    }
}

#[no_mangle]
pub extern "C" fn tokenizers_free_string(ptr: *mut c_char) {
    if !ptr.is_null() {
        unsafe {
            let _ = CString::from_raw(ptr);
        }
    }
}

#[no_mangle]
extern "C" fn tokenizers_get_decode_str(
    handle: *mut TokenizerWrapper,
    out_cstr: *mut *mut u8,
    out_len: *mut usize,
) {
    unsafe {
        *out_cstr = (*handle).decode_str.as_mut_ptr();
        *out_len = (&(*handle).decode_str).len();
    }
}

#[no_mangle]
extern "C" fn tokenizers_free(wrapper: *mut TokenizerWrapper) {
    unsafe {
        drop(Box::from_raw(wrapper));
    }
}

#[no_mangle]
extern "C" fn tokenizers_get_vocab_size(handle: *mut TokenizerWrapper, size: *mut usize) {
    unsafe {
        *size = (*handle).tokenizer.get_vocab_size(true);
    }
}

#[no_mangle]
extern "C" fn tokenizers_id_to_token(
    handle: *mut TokenizerWrapper,
    id: u32,
    out_cstr: *mut *mut u8,
    out_len: *mut usize,
) {
    unsafe {
        let str = (*handle).tokenizer.id_to_token(id);
        (*handle).id_to_token_result = match str {
            Some(s) => s,
            None => String::from(""),
        };

        *out_cstr = (*handle).id_to_token_result.as_mut_ptr();
        *out_len = (&(*handle).id_to_token_result).len();
    }
}

#[no_mangle]
extern "C" fn tokenizers_token_to_id(
    handle: *mut TokenizerWrapper,
    token: *const u8,
    len: usize,
    out_id: *mut i32,
) {
    unsafe {
        let token: &str = &String::from_utf8_lossy(std::slice::from_raw_parts(token, len));
        let id = (*handle).tokenizer.token_to_id(token);
        *out_id = match id {
            Some(id) => id as i32,
            None => -1,
        };
    }
}

#[no_mangle]
pub extern "C" fn tokenizers_build_engram_compressed_token_map(
    handle: *mut TokenizerWrapper,
    out_result: *mut TokenizerEncodeResult,
    out_compressed_vocab_size: *mut usize,
) {
    if out_result.is_null() || out_compressed_vocab_size.is_null() {
        return;
    }
    if handle.is_null() {
        unsafe {
            *out_result = TokenizerEncodeResult { token_ids: std::ptr::null_mut(), len: 0 };
            *out_compressed_vocab_size = 0;
        }
        return;
    }
    unsafe {
        let tokenizer = &(*handle).tokenizer;
        let vocab_size = tokenizer.get_vocab_size(true);
        let sentinel = "\u{E000}";
        let normalizer = Sequence::new(vec![
            NormalizerWrapper::from(NFKC),
            NormalizerWrapper::from(NFD),
            NormalizerWrapper::from(StripAccents),
            NormalizerWrapper::from(Lowercase),
            NormalizerWrapper::from(
                Replace::new(tokenizers::normalizers::replace::ReplacePattern::Regex(
                    "[ \\t\\r\\n]+".to_string(),
                ), " ")
                .unwrap(),
            ),
            NormalizerWrapper::from(
                Replace::new(tokenizers::normalizers::replace::ReplacePattern::Regex(
                    "^ $".to_string(),
                ), sentinel)
                .unwrap(),
            ),
            NormalizerWrapper::from(Strip::new(true, true)),
            NormalizerWrapper::from(
                Replace::new(tokenizers::normalizers::replace::ReplacePattern::String(
                    sentinel.to_string(),
                ), " ")
                .unwrap(),
            ),
        ]);

        let mut key_to_new: HashMap<String, u32> = HashMap::default();
        let mut lookup: Vec<u32> = Vec::with_capacity(vocab_size);
        for token_id in 0..vocab_size {
            let text = tokenizer
                .decode(&[token_id as u32], false)
                .unwrap_or_default();
            let key = if text.contains('\u{FFFD}') {
                tokenizer
                    .id_to_token(token_id as u32)
                    .unwrap_or_default()
            } else {
                let mut normalized = NormalizedString::from(text.as_str());
                let _ = normalizer.normalize(&mut normalized);
                let norm_str = normalized.get();
                if norm_str.is_empty() {
                    text
                } else {
                    norm_str.to_string()
                }
            };
            let next_id = key_to_new.len() as u32;
            let new_id = *key_to_new.entry(key).or_insert(next_id);
            lookup.push(new_id);
        }

        let compressed_vocab_size = key_to_new.len();
        let len = lookup.len();
        *out_compressed_vocab_size = compressed_vocab_size;
        *out_result = TokenizerEncodeResult {
            token_ids: Box::into_raw(lookup.into_boxed_slice()) as *mut u32,
            len,
        };
    }
}

#[test]
fn null_engram_handle_returns_empty_map() {
    let mut result = TokenizerEncodeResult { token_ids: std::ptr::null_mut(), len: 1 };
    let mut size = 1;
    tokenizers_build_engram_compressed_token_map(std::ptr::null_mut(), &mut result, &mut size);
    assert!(result.token_ids.is_null());
    assert_eq!((result.len, size), (0, 0));
}
