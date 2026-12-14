use revolta_common::logging::info;

use crate::Property;

pub(crate) fn log_stage(property: Property) {
    info!(
        "[graph] stage {}/{}: {} ({})",
        Property::ALL.iter().position(|&p| p == property).unwrap() + 1,
        Property::ALL.len(),
        property.name(),
        property.algorithm()
    );
}
