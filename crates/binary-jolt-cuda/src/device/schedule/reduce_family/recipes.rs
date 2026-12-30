//! The preparation kernel evaluates each read at a column and slot vertex.
//! Free row coordinates belong to the round equality windows. Offsets count fields.

use super::{FamilyProgram, ProgramError};
use binary_jolt_prover::stages::hosted::device::FamilyBankRecipe;
use binary_jolt_verifier::stages::reduce::cycles::family::{FamilyMember, TensorRead, Window};
use jolt_field::F128;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{OnceLock, PoisonError, RwLock};

const HEADER: usize = 4;
const PLAN_CACHE_LIMIT: usize = 32;

const WINDOW_TABLE_INLINE: usize = 0;
const WINDOW_EQ_INLINE: usize = 1;
const WINDOW_AFFINE_EQ: usize = 2;
const WINDOW_TABLE_REF: usize = 3;
const WINDOW_EQ_REF: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct SliceKey {
    addr: usize,
    len: usize,
}

impl SliceKey {
    fn of(slice: &[F128]) -> Self {
        Self {
            addr: slice.as_ptr().addr(),
            len: slice.len(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct BankKey {
    row: u64,
    column: usize,
    log_rows: u32,
    log_columns: u32,
    slot_bits: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct PlanKey {
    log_t: usize,
    banks: Vec<BankKey>,
}

impl PlanKey {
    fn new(member: &FamilyMember, recipes: &[FamilyBankRecipe]) -> Self {
        Self {
            log_t: member.log_t(),
            banks: recipes
                .iter()
                .map(|recipe| BankKey {
                    row: recipe.rect.row,
                    column: recipe.rect.column,
                    log_rows: recipe.rect.log_rows,
                    log_columns: recipe.rect.log_columns,
                    slot_bits: recipe.slot_bits,
                })
                .collect(),
        }
    }
}

#[derive(Default)]
struct PlanCache {
    entries: HashMap<PlanKey, FamilyProgram>,
    order: VecDeque<PlanKey>,
}

static PLAN_CACHE: OnceLock<RwLock<PlanCache>> = OnceLock::new();

fn pair(low: usize, high: usize) -> F128 {
    F128::from_raw(low as u128 | ((high as u128) << 64))
}

fn read_len(
    read: &TensorRead,
    seen_tables: &mut HashSet<SliceKey>,
    seen_eqs: &mut HashSet<SliceKey>,
) -> Option<usize> {
    let mut len = 2usize;
    for window in &read.windows {
        let payload = match window {
            Window::Table(_) => window.table_entries().unwrap_or_default().len(),
            Window::SharedTable(_) => {
                let entries = window.table_entries().unwrap_or_default();
                if entries.len() > 1 && !seen_tables.insert(SliceKey::of(entries)) {
                    1
                } else {
                    entries.len()
                }
            }
            Window::AffineEq { point, .. } => point.len().checked_add(1)?,
            Window::Eq(point) => point.len(),
            Window::SharedEq(point) => {
                if point.len() > 1 && !seen_eqs.insert(SliceKey::of(point)) {
                    1
                } else {
                    point.len()
                }
            }
            Window::PlacedEq(eq) => {
                let point = eq.point();
                if point.len() > 1 && !seen_eqs.insert(SliceKey::of(point)) {
                    1
                } else {
                    point.len()
                }
            }
            Window::Vertex(vertex) => vertex.coordinates().len(),
        };
        len = len.checked_add(1)?.checked_add(payload)?;
    }
    Some(len)
}

/// Job geometry can be shared across draws, but the number and widths of
/// reads contributing to those same banks can change.
pub(super) struct RecipeLayout {
    pub(super) fields: usize,
    offsets: Vec<Vec<Option<usize>>>,
}

impl RecipeLayout {
    pub(super) fn new(
        member: &FamilyMember,
        recipes: &[FamilyBankRecipe],
    ) -> Result<Self, ProgramError> {
        let mut fields = HEADER
            .checked_mul(recipes.len())
            .ok_or(ProgramError::Overflow)?;
        let mut offsets: Vec<Vec<Option<usize>>> = member
            .claims()
            .iter()
            .map(|claim| vec![None; claim.reads.len()])
            .collect();
        let mut seen_tables = HashSet::new();
        let mut seen_eqs = HashSet::new();
        for recipe in recipes {
            fields = recipe
                .reads
                .len()
                .checked_mul(2)
                .and_then(|n| n.checked_add(recipe.point.len()))
                .and_then(|n| fields.checked_add(n))
                .ok_or(ProgramError::Overflow)?;
            for &(claim, id) in &recipe.reads {
                let slot = &mut offsets[claim][id];
                if slot.is_none() {
                    *slot = Some(fields);
                    let added = read_len(
                        &member.claims()[claim].reads[id],
                        &mut seen_tables,
                        &mut seen_eqs,
                    )
                    .ok_or(ProgramError::Overflow)?;
                    fields = fields.checked_add(added).ok_or(ProgramError::Overflow)?;
                }
            }
        }
        Ok(Self { fields, offsets })
    }
}

impl FamilyProgram {
    pub(crate) fn from_recipes(
        member: &FamilyMember,
        recipes: &[FamilyBankRecipe],
    ) -> Result<Self, ProgramError> {
        let layout = RecipeLayout::new(member, recipes)?;
        Self::plan(member, recipes)?.bind_recipes(member, recipes, layout)
    }

    pub(super) fn plan(
        member: &FamilyMember,
        recipes: &[FamilyBankRecipe],
    ) -> Result<Self, ProgramError> {
        let key = PlanKey::new(member, recipes);
        let cache = PLAN_CACHE.get_or_init(Default::default);
        if let Some(hit) = cache
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .entries
            .get(&key)
        {
            return Ok(hit.clone());
        }
        let log_t = member.log_t();
        let program = Self::geometry(
            log_t,
            recipes.iter().map(|recipe| {
                let rect = recipe.rect;
                (
                    rect,
                    recipe.slot_bits,
                    (rect.row as usize >> log_t) << log_t,
                    rect.column / 64,
                )
            }),
        )?;
        let mut guard = cache.write().unwrap_or_else(PoisonError::into_inner);
        if !guard.entries.contains_key(&key) {
            if guard.order.len() >= PLAN_CACHE_LIMIT {
                if let Some(oldest) = guard.order.pop_front() {
                    let _ = guard.entries.remove(&oldest);
                }
            }
            guard.order.push_back(key.clone());
            let _ = guard.entries.insert(key, program.clone());
        }
        Ok(program)
    }

    pub(super) fn matches(&self, member: &FamilyMember, recipes: &[FamilyBankRecipe]) -> bool {
        self.log_t() == member.log_t()
            && self.banks().len() == recipes.len()
            && self.banks().iter().zip(recipes).all(|(bank, recipe)| {
                let rect = recipe.rect;
                rect.row == (bank.sheet_start + bank.local) as u64
                    && rect.column == 64 * bank.word
                    && rect.log_columns == 6
                    && rect.log_rows as usize == bank.log_rows
                    && recipe.slot_bits == bank.slot_bits
            })
    }

    pub(super) fn bind_recipes(
        &self,
        member: &FamilyMember,
        recipes: &[FamilyBankRecipe],
        layout: RecipeLayout,
    ) -> Result<Self, ProgramError> {
        let mut program = self.clone();
        let mut image = Vec::with_capacity(layout.fields);
        image.resize(HEADER * recipes.len(), F128::default());
        let mut table_offsets = HashMap::new();
        let mut eq_offsets = HashMap::new();
        for (index, (bank, recipe)) in self.banks().iter().zip(recipes).enumerate() {
            let n = bank.log_rows - bank.slot_bits;
            if recipe.point.len() != n {
                return Err(ProgramError::Geometry(index));
            }
            let point = image.len();
            image.extend_from_slice(&recipe.point);
            let terms = image.len();
            image.resize(terms + 2 * recipe.reads.len(), F128::default());
            image[HEADER * index..HEADER * (index + 1)].copy_from_slice(&[
                pair(self.offsets[index], bank.slot_bits),
                pair(point, n),
                pair(bank.local >> bank.log_rows, self.log_t() - bank.slot_bits),
                pair(terms, recipe.reads.len()),
            ]);
            for (i, &(claim, id)) in recipe.reads.iter().enumerate() {
                let read = &member.claims()[claim].reads[id];
                let rect = read.rect;
                if read.variables() >= u64::BITS as usize {
                    return Err(ProgramError::Geometry(index));
                }
                let at = layout.offsets[claim][id].ok_or(ProgramError::Overflow)?;
                if at == image.len() {
                    visit_read(
                        read,
                        member.gammas()[claim],
                        &mut table_offsets,
                        &mut eq_offsets,
                        &mut image,
                    );
                }
                let word = recipe.rect.column;
                let width = 1usize << rect.log_columns;
                let start = rect.column.saturating_sub(word);
                let stop = (rect.column + width).saturating_sub(word).min(64);
                if start >= stop {
                    return Err(ProgramError::Geometry(index));
                }
                let mut mask = (u64::MAX << start) & (u64::MAX >> (64 - stop));
                for &column in &read.omitted {
                    if let Some(bit) = (rect.column + column)
                        .checked_sub(word)
                        .filter(|&bit| bit < 64)
                    {
                        mask &= !(1 << bit);
                    }
                }
                // For a sub-word rectangle the first active bit cancels the
                // wrapped negative column displacement.
                let row = recipe
                    .rect
                    .row
                    .checked_sub(rect.row)
                    .ok_or(ProgramError::Geometry(index))?;
                let base = (row << rect.log_columns)
                    .wrapping_add(word as u64)
                    .wrapping_sub(rect.column as u64);
                image[terms + 2 * i] = pair(at, mask as usize);
                image[terms + 2 * i + 1] = pair(base as usize, rect.log_columns as usize);
            }
        }
        if image.len() != layout.fields {
            return Err(ProgramError::Overflow);
        }
        if !recipes.is_empty() {
            program.generated_end = Some(
                self.work_fields()
                    .checked_add(self.dense_fields)
                    .ok_or(ProgramError::Overflow)?,
            );
        }
        program.consts = image;
        Ok(program)
    }
}

fn emit_shared_slice(
    inline_kind: usize,
    ref_kind: usize,
    bits: usize,
    slice: &[F128],
    offsets: &mut HashMap<SliceKey, usize>,
    image: &mut Vec<F128>,
) {
    if slice.len() > 1 {
        let key = SliceKey::of(slice);
        if let Some(&offset) = offsets.get(&key) {
            image.push(pair(ref_kind, bits));
            image.push(pair(offset, 0));
            return;
        }
        image.push(pair(inline_kind, bits));
        let offset = image.len();
        let _ = offsets.insert(key, offset);
        image.extend_from_slice(slice);
    } else {
        image.push(pair(inline_kind, bits));
        image.extend_from_slice(slice);
    }
}

fn visit_read(
    read: &TensorRead,
    gamma: F128,
    table_offsets: &mut HashMap<SliceKey, usize>,
    eq_offsets: &mut HashMap<SliceKey, usize>,
    image: &mut Vec<F128>,
) {
    image.push(gamma);
    image.push(pair(read.windows.len(), 0));
    for window in &read.windows {
        let bits = window.variables();
        match window {
            Window::Table(_) => {
                image.push(pair(WINDOW_TABLE_INLINE, bits));
                image.extend_from_slice(window.table_entries().unwrap_or_default());
            }
            Window::SharedTable(_) => {
                let entries = window.table_entries().unwrap_or_default();
                emit_shared_slice(
                    WINDOW_TABLE_INLINE,
                    WINDOW_TABLE_REF,
                    bits,
                    entries,
                    table_offsets,
                    image,
                );
            }
            Window::AffineEq { point, constant } => {
                image.push(pair(WINDOW_AFFINE_EQ, bits));
                image.push(*constant);
                image.extend_from_slice(point);
            }
            Window::Eq(point) => {
                image.push(pair(WINDOW_EQ_INLINE, bits));
                image.extend_from_slice(point);
            }
            Window::SharedEq(point) => {
                emit_shared_slice(
                    WINDOW_EQ_INLINE,
                    WINDOW_EQ_REF,
                    bits,
                    point,
                    eq_offsets,
                    image,
                );
            }
            Window::PlacedEq(eq) => {
                emit_shared_slice(
                    WINDOW_EQ_INLINE,
                    WINDOW_EQ_REF,
                    bits,
                    eq.point(),
                    eq_offsets,
                    image,
                );
            }
            Window::Vertex(vertex) => {
                image.push(pair(WINDOW_EQ_INLINE, bits));
                image.extend(vertex.coordinates());
            }
        }
    }
}
