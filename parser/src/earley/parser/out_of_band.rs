//! Out-of-band token events for Scheme-3 mixed vocabularies.
//!
//! Ordinary token bytes are always data, including every 0xFF value. A token
//! range creates a direct-ID event from the current Earley/lexeme state; it
//! never requires the token to be intrinsically special. The legacy FF[id]
//! vector is retained only as an internal rollback/accounting frame and is
//! never scanned as mixed data.

use super::*;

impl ParserState {
    fn out_of_band_direct_frame(&mut self, tok_id: TokenId) -> Option<Vec<u8>> {
        if !self.lexer_spec().has_token_ranges() {
            return None;
        }
        self.run_speculative("out_of_band_token_event", |state| {
            state.flush_and_check_numeric(tok_id)
        })
        .map(|_| self.tok_env.tok_trie().decode_as_special(tok_id))
    }

    fn reject_non_event_special(&self, tok_id: TokenId) -> Result<()> {
        let trie = self.tok_env.tok_trie();
        ensure!(
            !trie.is_special_token(tok_id) && !trie.token(tok_id).is_empty(),
            "out-of-band special token {tok_id} has no legal direct-ID event"
        );
        Ok(())
    }

    pub(super) fn native_forced_special_len(&self, tok_id: TokenId) -> Option<usize> {
        let trie = self.tok_env.tok_trie();
        let in_band_special = trie.uses_in_band_special_tokens() && trie.is_special_token(tok_id);
        let out_of_band_direct = !trie.uses_in_band_special_tokens()
            && self
                .lexer_spec()
                .lexemes
                .iter()
                .any(|lexeme| lexeme.contains_token(tok_id));
        if !in_band_special && !out_of_band_direct {
            return None;
        }
        let start = self.byte_to_token_idx.len();
        let pending = self.bytes.get(start..)?;
        if pending.is_empty()
            || (in_band_special && pending[0] == TokTrie::SPECIAL_TOKEN_MARKER)
            || (out_of_band_direct && pending.starts_with(&trie.decode_as_special(tok_id)))
        {
            return None;
        }
        let event_bytes = if out_of_band_direct {
            let token_bytes = trie.token(tok_id);
            if token_bytes.is_empty() || !pending.starts_with(token_bytes) {
                return None;
            }
            token_bytes.len()
        } else {
            pending.len()
        };
        Some(event_bytes)
    }

    /// Validate the same Data/DirectId event semantics used by apply_token.
    /// No branch in this routine interprets a data byte as a control marker.
    pub(super) fn validate_tokens_out_of_band(
        &mut self,
        tokens: &[TokenId],
        masked_forced_token: Option<TokenId>,
    ) -> usize {
        self.assert_definitive();
        self.run_speculative("validate_tokens_out_of_band", |state| {
            state.scratch.log_override = true;
            let mut applied_idx = state.byte_to_token_idx.len();
            let tok_env = state.tok_env.clone();
            let trie = tok_env.tok_trie();
            let has_token_ranges = state.lexer_spec().has_token_ranges();
            let mut recog = ParserRecognizer::new(state);
            for (tidx, &tok) in tokens.iter().enumerate() {
                if recog.is_cancelled() {
                    return tidx;
                }
                let state = &mut recog.state;
                if trie.eos_tokens().contains(&tok) {
                    if applied_idx == state.bytes.len() && state.is_accepting_inner() {
                        return tidx + 1;
                    } else {
                        return tidx;
                    }
                }

                // A singleton mask may select the native special-token spelling
                // for ordinary bytes that force_bytes() already appended. Match
                // consume_token()'s non-committing fast path locally; the parser
                // state and the mask hint itself remain untouched.
                if tidx == 0 && masked_forced_token == Some(tok) {
                    if let Some(event_bytes) = state.native_forced_special_len(tok) {
                        applied_idx += event_bytes;
                        continue;
                    }
                }

                if has_token_ranges {
                    let saved_parser_state = state.save_state();
                    if let Some(idx) = state.flush_and_check_numeric(tok) {
                        let frame = trie.decode_as_special(tok);
                        if applied_idx >= state.bytes.len() {
                            let ok = state.add_numeric_token(idx, &frame);
                            assert!(ok.is_ok());
                            continue;
                        }
                        if state.bytes[applied_idx..].starts_with(&frame) {
                            applied_idx += frame.len();
                            continue;
                        }
                        return tidx;
                    }
                    state.restore_state(saved_parser_state);
                }

                if state.reject_non_event_special(tok).is_err() {
                    return tidx;
                }
                let token_bytes = trie.token(tok);
                for &b in token_bytes {
                    if recog.is_cancelled() {
                        return tidx;
                    }
                    if applied_idx < recog.state.bytes.len() {
                        if recog.state.bytes[applied_idx] == b {
                            applied_idx += 1;
                        } else {
                            return tidx;
                        }
                    } else if recog.try_push_byte(b) {
                        // Ordinary mixed data has no reserved byte value.
                        continue;
                    } else {
                        return tidx;
                    }
                }
            }
            tokens.len()
        })
    }

    pub(super) fn apply_token_out_of_band(
        &mut self,
        tok_bytes: &[u8],
        tok_id: TokenId,
    ) -> Result<usize> {
        self.assert_definitive();
        ensure!(
            !self.tok_env.tok_trie().uses_in_band_special_tokens(),
            "out-of-band event path called with a legacy trie"
        );

        if let Some(frame) = self.out_of_band_direct_frame(tok_id) {
            self.last_token_event_bytes = frame.len();
            let applied_idx0 = self.byte_to_token_idx.len();
            if applied_idx0 == self.bytes.len() {
                // A direct-ID event has no mixed-data byte transition.
                let row_idx = self.num_rows() - 1;
                self.row_infos[row_idx].apply_token_idx(self.token_idx);
                self.lexer_stack_flush_position = 0;
                let idx = self.flush_and_check_numeric(tok_id).ok_or_else(|| {
                    anyhow::anyhow!("direct-ID event disappeared after speculative resolution")
                })?;
                self.add_numeric_token(idx, &frame)?;

                // Mirror the legacy numeric-token path: flush_lexer() records
                // one synthetic stack entry when it closes a pending lexeme.
                // Keeping it after the direct event breaks the byte/stack
                // invariant for non-empty any_text before a special token.
                if self.lexer_stack_flush_position > 0 {
                    assert!(self.lexer_stack_flush_position + 1 < self.lexer_stack.len());
                    self.lexer_stack.remove(self.lexer_stack_flush_position);
                }
                debug_def!(
                    self,
                    "out-of-band direct ID: {:?} bytes={:?}",
                    tok_id,
                    frame
                );
                #[cfg(test)]
                crate::cancellation::checkpoint("out_of_band_direct_id");
                return Ok(0);
            }

            // After rollback the canonical event frame is already present.
            // Replaying it must not feed those bytes into the mixed lexer.
            ensure!(
                self.bytes[applied_idx0..].starts_with(&frame),
                "direct-ID event {tok_id} does not match the rollback frame"
            );
            return self.apply_out_of_band_bytes(&frame, tok_id, true);
        }

        self.reject_non_event_special(tok_id)?;
        self.last_token_event_bytes = tok_bytes.len();
        self.apply_out_of_band_bytes(tok_bytes, tok_id, false)
    }

    /// Apply ordinary mixed data, or replay an already checked direct frame.
    /// This is the native baseline data loop with the direct-ID fast path and
    /// every in-band control-byte alignment branch removed.
    fn apply_out_of_band_bytes(
        &mut self,
        tok_bytes: &[u8],
        _tok_id: TokenId,
        replay_direct_event: bool,
    ) -> Result<usize> {
        self.assert_definitive();

        item_trace!("apply_token: {:?}", String::from_utf8_lossy(tok_bytes));

        let mut check_lexer_max_tokens = false;

        let mut row_to_apply = self.num_rows() - 1;

        // find first row to apply new token idx
        let applied_idx0 = self.byte_to_token_idx.len();
        while row_to_apply > 0 {
            if self.row_infos[row_to_apply].start_byte_idx <= applied_idx0 {
                break;
            }
            row_to_apply -= 1;
        }

        for (bidx, &b) in tok_bytes.iter().enumerate() {
            self.check_cancelled()?;
            check_lexer_max_tokens = false;
            let applied_idx = self.byte_to_token_idx.len();
            if applied_idx >= self.bytes.len() {
                assert!(applied_idx == self.bytes.len());

                let row_idx = self.num_rows() - 1;

                self.row_infos[row_idx].apply_token_idx(self.token_idx);

                let (ok, bt) = self.try_push_byte_definitive(Some(b));
                self.check_cancelled()?;
                if !ok {
                    bail!(
                        "token {:?} doesn't satisfy the grammar; byte {:?} fails parse",
                        String::from_utf8_lossy(tok_bytes),
                        b as char,
                    );
                }
                if bt > 0 {
                    self.byte_to_token_idx.truncate(self.bytes.len());
                    let bt = bt + (tok_bytes.len() - bidx - 1);
                    return Ok(bt);
                }
                if row_idx == self.num_rows() - 1 {
                    // if we didn't push a new row, and are at the end of the current token,
                    // check on max_tokens
                    check_lexer_max_tokens = true;
                }
            } else {
                if self.bytes[applied_idx] != b {
                    bail!(
                        "token {:?} doesn't satisfy the grammar; forced bytes: got {:?}; applying {:?}",
                        String::from_utf8_lossy(tok_bytes),
                        self.bytes[applied_idx] as char,
                        b as char,
                    );
                }
            }

            self.byte_to_token_idx
                .push(self.token_idx.try_into().unwrap());
        }

        item_trace!(
            "apply_token: ok, {}/{}",
            self.byte_to_token_idx.len(),
            self.bytes.len()
        );

        for idx in row_to_apply..self.num_rows() {
            // for all rows fully contained (so far) in the new token, reset token idx
            if self.row_infos[idx].start_byte_idx >= applied_idx0 {
                self.row_infos[idx].set_token_idx(self.token_idx);
            } else {
                // otherwise, just apply it
                self.row_infos[idx].apply_token_idx(self.token_idx);
            }
        }

        if check_lexer_max_tokens {
            let row_idx = self.num_rows() - 1;

            let mut pop_classes = HashSet::default();
            let mut stack_ptr = self.rows[row_idx].grammar_stack_ptr;
            while stack_ptr.as_usize() > 0 {
                let grm_top = &self.scratch.grammar_stack[stack_ptr.as_usize()];
                if grm_top.token_horizon <= self.token_idx as u32 + 1 {
                    pop_classes.insert(grm_top.grammar_id);
                    stack_ptr = grm_top.back_ptr;
                } else {
                    break;
                }
            }

            let info = &self.row_infos[row_idx];
            let info_tokens = std::cmp::max(
                0,
                self.token_idx as isize + 1 - info.token_idx_start as isize,
            ) as usize;
            let lex_state = self.lexer_state().lexer_state;
            let mut limit = self.lexer_spec().alloc_lexeme_set();
            let mut num_limit = 0;
            {
                let possible_lexemes = self.lexer().possible_lexemes(lex_state);
                for lex in possible_lexemes.iter() {
                    let lex_spec = self.lexer_spec().lexeme_spec(lex);
                    let max_tokens = lex_spec.max_tokens();
                    let class_ok = !pop_classes.contains(&lex_spec.class());
                    // let max_tokens = *info.max_tokens.get(&lex).unwrap_or(&usize::MAX);
                    debug!(
                        "  max_tokens: {} max={} info={} class_ok={}",
                        self.lexer().dbg_lexeme(&Lexeme::single_idx(lex)),
                        max_tokens,
                        info_tokens,
                        class_ok
                    );
                    if info_tokens < max_tokens && class_ok {
                        limit.add(lex);
                    } else {
                        num_limit += 1;
                    }
                }
            }
            if num_limit > 0 {
                debug!(
                    "  max_tokens limiting to: {}",
                    self.lexer_spec().dbg_lexeme_set(&limit)
                );
                let new_state = self.lexer_mut().limit_state_to(lex_state, &limit);
                if new_state.is_dead() {
                    debug!("  limited everything; forcing EOI");
                    let (ok, bt) = self.try_push_byte_definitive(None);
                    assert!(bt == 0);
                    if !ok {
                        debug!("parse reject on max_tokens");
                        return Ok(0);
                    }
                } else {
                    self.lexer_stack.last_mut().unwrap().lexer_state = new_state;
                }
            }
        }

        let item_count = self.curr_row().item_indices().count();
        if item_count > self.limits.max_items_in_row {
            bail!(
                "Current row has {} items; max is {}; consider making your grammar left-recursive if it's right-recursive",
                item_count,
                self.limits.max_items_in_row,
            );
        }

        if false {
            self.print_row(self.num_rows() - 1);
        }

        if replay_direct_event && self.lexer_stack_flush_position > 0 {
            // The prepared mask may have pre-forced the canonical direct frame.
            // Replay assigns token indices to that frame; remove the same
            // synthetic pending-lexeme entry as the committed direct path.
            assert!(self.lexer_stack_flush_position + 1 < self.lexer_stack.len());
            self.lexer_stack.remove(self.lexer_stack_flush_position);
        }

        self.assert_definitive();

        Ok(0)
    }
}
