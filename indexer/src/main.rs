// Vigilant indexer: Rust only for fast indexing, Python decides.
//
// Usage: vigilant-indexer <root>
// Output: one JSON object per .py file on stdout:
//   {"path":"a/b.py","hash":"<fnv1a hex>","symbols":["f","C"],
//    "imports":["os"],"lines":42}
// Std only. Skips .git, __pycache__, .venv, node_modules, target.
use std::fs;
use std::path::{Path, PathBuf};

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for byte in bytes {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

fn json_escape(text: &str) -> String {
    let mut out = String::new();
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn json_list(items: &[String]) -> String {
    let parts: Vec<String> = items
        .iter()
        .map(|item| format!("\"{}\"", json_escape(item)))
        .collect();
    format!("[{}]", parts.join(","))
}

fn scan(text: &str) -> (Vec<String>, Vec<String>) {
    let mut symbols = Vec::new();
    let mut imports = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim_start();
        for prefix in ["def ", "async def ", "class "] {
            if let Some(rest) = trimmed.strip_prefix(prefix) {
                let name: String = rest
                    .chars()
                    .take_while(|c| c.is_alphanumeric() || *c == '_')
                    .collect();
                if !name.is_empty() && !symbols.contains(&name) {
                    symbols.push(name);
                }
            }
        }
        if let Some(rest) = trimmed.strip_prefix("import ") {
            for part in rest.split(',') {
                let name = part.trim().split([' ', '.']).next().unwrap_or("");
                if !name.is_empty() && !imports.contains(&name.to_string()) {
                    imports.push(name.to_string());
                }
            }
        }
        if let Some(rest) = trimmed.strip_prefix("from ") {
            let name = rest.trim().split([' ', '.']).next().unwrap_or("");
            if !name.is_empty() && !imports.contains(&name.to_string()) {
                imports.push(name.to_string());
            }
        }
    }
    (symbols, imports)
}

fn walk(dir: &Path, root: &Path, files: &mut Vec<PathBuf>) {
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(_) => return,
    };
    let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    paths.sort();
    for path in paths {
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default();
        if path.is_dir() {
            if !matches!(
                name.as_str(),
                ".git" | "__pycache__" | ".venv" | "node_modules" | "target"
            ) {
                walk(&path, root, files);
            }
        } else if name.ends_with(".py") {
            files.push(path);
        }
    }
    let _ = root;
}

fn main() {
    let root = std::env::args()
        .nth(1)
        .unwrap_or_else(|| ".".to_string());
    let root_path = Path::new(&root);
    let mut files = Vec::new();
    walk(root_path, root_path, &mut files);
    for path in files {
        let bytes = match fs::read(&path) {
            Ok(bytes) => bytes,
            Err(_) => continue,
        };
        let text = String::from_utf8_lossy(&bytes);
        let (symbols, imports) = scan(&text);
        let relative = path
            .strip_prefix(root_path)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");
        println!(
            "{{\"path\":\"{}\",\"hash\":\"{:016x}\",\"symbols\":{},\"imports\":{},\"lines\":{}}}",
            json_escape(&relative),
            fnv1a(&bytes),
            json_list(&symbols),
            json_list(&imports),
            text.lines().count()
        );
    }
}
