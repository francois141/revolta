use std::ops::Range;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Grid {
    pub name: &'static str,
    pub row_name: &'static str,
    pub rows: u32,
    pub cols: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Row(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Column(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Rectangle {
    pub row: Row,
    pub rows: u32,
    pub col: Column,
    pub cols: u32,
}

impl Rectangle {
    pub fn fits(self, grid: &Grid) -> bool {
        self.rows > 0
            && self.cols > 0
            && self.rows <= grid.rows.saturating_sub(self.row.0)
            && self.cols <= grid.cols.saturating_sub(self.col.0)
    }

    pub(crate) fn row_range(self) -> Range<u32> {
        self.row.0..self.row.0 + self.rows
    }

    pub(crate) fn column_range(self) -> Range<u32> {
        self.col.0..self.col.0 + self.cols
    }
}
