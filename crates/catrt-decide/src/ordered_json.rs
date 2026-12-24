//! Zero-dependency insertion-order-preserving JSON parser (matches Python `json.loads()`).
//! Preserves exact object key order for `questions` (Q1, Q2, ...), `choice.criteria` (A, B, ...),
//! and `state`/`instructions`/`criteria` serialization (`json.dumps(..., ensure_ascii=False)`).

#[derive(Clone, Debug)]
pub enum OrdVal {
    Null,
    Bool(bool),
    Num(String),
    Str(String),
    Arr(Vec<OrdVal>),
    Obj(Vec<(String, OrdVal)>),
}

impl OrdVal {
    pub fn as_str(&self) -> Option<&str> {
        match self { OrdVal::Str(s) => Some(s), _ => None }
    }
    pub fn as_arr(&self) -> Option<&[OrdVal]> {
        match self { OrdVal::Arr(a) => Some(a), _ => None }
    }
    pub fn as_obj(&self) -> Option<&[(String, OrdVal)]> {
        match self { OrdVal::Obj(o) => Some(o), _ => None }
    }
    pub fn get(&self, key: &str) -> Option<&OrdVal> {
        self.as_obj()?.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }
    /// Exact match with Python `json.dumps(val, ensure_ascii=False)` default separators `", "` and `": "`.
    pub fn to_py_json(&self) -> String {
        match self {
            OrdVal::Null => "null".into(),
            OrdVal::Bool(b) => if *b { "true" } else { "false" }.into(),
            OrdVal::Num(n) => n.clone(),
            OrdVal::Str(s) => serde_json::to_string(s).unwrap_or_else(|_| "\"\"".into()),
            OrdVal::Arr(a) => {
                let parts: Vec<String> = a.iter().map(OrdVal::to_py_json).collect();
                format!("[{}]", parts.join(", "))
            }
            OrdVal::Obj(m) => {
                let parts: Vec<String> = m
                    .iter()
                    .map(|(k, v)| format!("{}: {}", serde_json::to_string(k).unwrap(), v.to_py_json()))
                    .collect();
                format!("{{{}}}", parts.join(", "))
            }
        }
    }
    pub fn to_serde(&self) -> serde_json::Value {
        serde_json::from_str(&self.to_py_json()).unwrap_or(serde_json::Value::Null)
    }
}

struct Parser<'a> {
    b: &'a [u8],
    i: usize,
    depth: usize,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while self.i < self.b.len() {
            match self.b[self.i] {
                b' ' | b'\t' | b'\r' | b'\n' => self.i += 1,
                _ => break,
            }
        }
    }
    fn parse_str(&mut self) -> Result<String, String> {
        if self.i >= self.b.len() || self.b[self.i] != b'"' {
            return Err("expected '\"'".into());
        }
        let start = self.i;
        self.i += 1;
        while self.i < self.b.len() {
            match self.b[self.i] {
                b'\\' => {
                    if self.i + 1 >= self.b.len() {
                        return Err("unterminated escape".into());
                    }
                    self.i += 2;
                }
                b'"' => {
                    self.i += 1;
                    let slice = std::str::from_utf8(&self.b[start..self.i])
                        .map_err(|e| format!("utf8: {e}"))?;
                    return serde_json::from_str::<String>(slice).map_err(|e| format!("str: {e}"));
                }
                _ => self.i += 1,
            }
        }
        Err("unterminated string".into())
    }
    fn parse_val(&mut self) -> Result<OrdVal, String> {
        self.depth += 1;
        if self.depth > 128 {
            return Err("nesting too deep".into());
        }
        self.skip_ws();
        if self.i >= self.b.len() {
            return Err("unexpected EOF".into());
        }
        let out = match self.b[self.i] {
            b'"' => OrdVal::Str(self.parse_str()?),
            b'{' => {
                self.i += 1;
                let mut map = Vec::new();
                self.skip_ws();
                if self.i < self.b.len() && self.b[self.i] == b'}' {
                    self.i += 1;
                } else {
                    loop {
                        self.skip_ws();
                        let k = self.parse_str()?;
                        self.skip_ws();
                        if self.i >= self.b.len() || self.b[self.i] != b':' {
                            return Err("expected ':'".into());
                        }
                        self.i += 1;
                        let v = self.parse_val()?;
                        if let Some(pos) = map.iter().position(|(ek, _)| ek == &k) {
                            map[pos].1 = v;
                        } else {
                            map.push((k, v));
                        }
                        self.skip_ws();
                        if self.i >= self.b.len() { return Err("unterminated object".into()); }
                        match self.b[self.i] {
                            b',' => self.i += 1,
                            b'}' => { self.i += 1; break; }
                            _ => return Err("expected ',' or '}'".into()),
                        }
                    }
                }
                OrdVal::Obj(map)
            }
            b'[' => {
                self.i += 1;
                let mut arr = Vec::new();
                self.skip_ws();
                if self.i < self.b.len() && self.b[self.i] == b']' {
                    self.i += 1;
                } else {
                    loop {
                        arr.push(self.parse_val()?);
                        self.skip_ws();
                        if self.i >= self.b.len() { return Err("unterminated array".into()); }
                        match self.b[self.i] {
                            b',' => self.i += 1,
                            b']' => { self.i += 1; break; }
                            _ => return Err("expected ',' or ']'".into()),
                        }
                    }
                }
                OrdVal::Arr(arr)
            }
            b't' if self.b[self.i..].starts_with(b"true") => { self.i += 4; OrdVal::Bool(true) }
            b'f' if self.b[self.i..].starts_with(b"false") => { self.i += 5; OrdVal::Bool(false) }
            b'n' if self.b[self.i..].starts_with(b"null") => { self.i += 4; OrdVal::Null }
            b'-' | b'0'..=b'9' => {
                let s = self.i;
                while self.i < self.b.len() {
                    match self.b[self.i] {
                        b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9' => self.i += 1,
                        _ => break,
                    }
                }
                let raw = std::str::from_utf8(&self.b[s..self.i]).map_err(|e| e.to_string())?;
                let _: serde_json::Number = serde_json::from_str(raw).map_err(|e| format!("invalid number: {e}"))?;
                OrdVal::Num(raw.to_string())
            }
            c => return Err(format!("unexpected byte '{}'", c as char)),
        };
        self.depth -= 1;
        Ok(out)
    }
}

pub fn parse_ordered_json(bytes: &[u8]) -> Result<OrdVal, String> {
    let mut p = Parser { b: bytes, i: 0, depth: 0 };
    let v = p.parse_val()?;
    p.skip_ws();
    if p.i != p.b.len() {
        return Err("trailing characters".into());
    }
    Ok(v)
}
