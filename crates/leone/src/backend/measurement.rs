use serde::{Deserialize, Deserializer, Serialize};

pub(crate) const DEFAULT_REASON_BYTES: usize = 128;

/// States whether a measurement contains an observed value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MeasurementStatus {
    /// The value was observed by the service.
    Observed,
    /// The service could not observe the value.
    Unavailable,
    /// The value does not apply to this record.
    NotApplicable,
}

/// Stores a measurement without turning an absent value into zero.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Measurement<T> {
    value: Option<T>,
    status: MeasurementStatus,
    reason: Option<String>,
}

impl<T> Measurement<T> {
    /// Creates an observed measurement.
    pub fn observed(value: T) -> Self {
        Self {
            value: Some(value),
            status: MeasurementStatus::Observed,
            reason: None,
        }
    }

    /// Creates a missing measurement with an explicit reason.
    pub fn unavailable(reason: impl Into<String>) -> Self {
        Self {
            value: None,
            status: MeasurementStatus::Unavailable,
            reason: Some(bound_reason(reason.into())),
        }
    }

    /// Returns the measurement state.
    pub fn status(&self) -> MeasurementStatus {
        self.status
    }

    /// Returns the value when the measurement was observed.
    pub fn value(&self) -> Option<&T> {
        self.value.as_ref()
    }

    /// Returns the explicit absence reason.
    pub fn reason(&self) -> Option<&str> {
        self.reason.as_deref()
    }
}

impl<'de, T> Deserialize<'de> for Measurement<T>
where
    T: Deserialize<'de>,
{
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct Wire<T> {
            value: Option<T>,
            status: MeasurementStatus,
            reason: Option<String>,
        }

        let wire = Wire::deserialize(deserializer)?;
        let valid = match wire.status {
            MeasurementStatus::Observed => wire.value.is_some() && wire.reason.is_none(),
            MeasurementStatus::Unavailable | MeasurementStatus::NotApplicable => {
                wire.value.is_none()
                    && wire.reason.as_ref().is_some_and(|reason| {
                        !reason.is_empty() && reason.len() <= DEFAULT_REASON_BYTES
                    })
            }
        };
        if !valid {
            return Err(serde::de::Error::custom(
                "measurement value, status, and reason disagree",
            ));
        }
        Ok(Self {
            value: wire.value,
            status: wire.status,
            reason: wire.reason,
        })
    }
}

fn bound_reason(reason: String) -> String {
    if reason.len() <= DEFAULT_REASON_BYTES {
        reason
    } else {
        "reason_exceeds_bound".to_owned()
    }
}
