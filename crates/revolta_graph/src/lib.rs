mod builder;
mod custom_rules;
mod dump;
mod graph;
mod happens_before;
mod ids;
mod model;
mod properties;
mod race_check;
mod report;
mod result;
mod stage_log;
mod synchronization_check;

use happens_before::{HappensBefore, Refused, Relation};
use stage_log::log_stage;

pub use builder::*;
pub use custom_rules::*;
pub use graph::EventGraph;
pub use ids::*;
pub use model::*;
pub use properties::*;
pub use race_check::*;
pub use report::*;
pub use result::*;
pub use revolta_common::rectangle::{Column, Grid, Rectangle, Row};
pub use synchronization_check::*;

pub fn check_graph(graph: &EventGraph) -> GraphReport {
    log_stage(Property::Separation);
    let candidate = HappensBefore::extract(graph, Refused::default(), Relation::Execution);
    let (separation, refused) = synchronization_check::separate(&candidate);

    log_stage(Property::Prefixes);
    let execution = if refused.0.is_empty() {
        candidate
    } else {
        HappensBefore::extract(graph, refused.clone(), Relation::Execution)
    };

    let prefixes = custom_rules::check_prefixes(&execution);
    drop(execution);

    log_stage(Property::Conflicts);
    let memory = HappensBefore::extract(graph, refused, Relation::Memory);
    let conflicts = race_check::check_conflicts(&memory);

    log_stage(Property::Rules);
    let rules = custom_rules::check_custom(&memory);

    GraphReport {
        terminal: graph.terminal().clone(),
        separation,
        prefixes,
        conflicts,
        rules,
    }
}
