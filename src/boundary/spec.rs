//! # Module `boundary::spec`
//!
//! External, serialisable description of boundary conditions — the boundary
//! part of the WHAT-axis configuration
//! ([DT-027](https://github.com/biface/oxiflow/issues/75) amendment 1,
//! [#108](https://github.com/biface/oxiflow/issues/108)).
//!
//! [`BoundaryConditionSpec`] names one of the conditions of this module and
//! its parameters; [`BoundaryValueSpec`] describes a value that depends on
//! time, or on position and time. Both are consumed by [`DomainSpec`](crate::solver::DomainSpec).
//!
//! A function of time held as a Rust closure, as
//! [`Dirichlet::of_t`](super::Dirichlet::of_t) takes, has no serialisable
//! form: its type gives its signature, not the function. [`BoundaryValueSpec`]
//! describes the function instead (a constant, a parametric profile, a
//! tabulated series, or an [`Expression`]), and the value is rebuilt from that
//! description when the domain is built.

use super::danckwerts::{DanckwertsInlet, DanckwertsOutlet};
use super::dirichlet::Dirichlet;
use super::flux::{Neumann, Robin};
use super::injection::{InjectionInlet, TemporalInjection};
use super::outflow::Outflow;
use super::value::PrescribedValue;
use super::BoundaryCondition;
use crate::context::calculators::tabulated::{Interpolation, TabulatedSeries};
use crate::context::error::OxiflowError;
use crate::context::variable::ContextVariable;
use crate::expression::Expression;
use crate::mesh::{BoundaryRegionSpec, Mesh};
use std::sync::Arc;

/// A value that depends on time, or on position and time.
///
/// With the `serde` feature:
///
/// ```text
/// value: { Constant: 1.0 }
/// value: { Profile: { Gaussian: { center: 5.0, width: 1.0, peak_concentration: 2.0 } } }
/// value: { Tabulated: { points: [[0.0, 0.0], [10.0, 1.0]], interpolation: Linear } }
/// value: { Expression: { Mul: [ { Constant: 0.5 }, { Coord: 1 } ] } }
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
pub enum BoundaryValueSpec {
    /// The same value at every time.
    Constant(f64),
    /// A parametric profile of time; see [`TemporalInjection`].
    Profile(TemporalInjection),
    /// `(t, value)` pairs, interpolated between them and held at the end
    /// values outside their range, as
    /// [`ExternalTabulated`](crate::context::calculators::ExternalTabulated)
    /// does. At least two points, `t` strictly ascending, checked when the
    /// domain is built.
    Tabulated {
        /// `(t, value)` pairs, `t` strictly ascending.
        points: Vec<(f64, f64)>,
        /// Interpolation between the points.
        interpolation: Interpolation,
    },
    /// A function of position and time
    /// ([#276](https://github.com/biface/oxiflow/issues/276)). Building the
    /// domain refuses one that reads a coordinate the mesh does not have.
    Expression(Expression),
}

/// Former name of [`BoundaryValueSpec`], from when the value could not depend
/// on the position. Removed in v0.20.0
/// ([#263](https://github.com/biface/oxiflow/issues/263)).
#[deprecated(since = "0.11.0", note = "renamed `BoundaryValueSpec`")]
pub type TimeFunctionSpec = BoundaryValueSpec;

/// Which boundary condition to build, and with what parameters.
///
/// With the `serde` feature, a condition is written as its variant name
/// around its parameters:
///
/// ```text
/// boundary_conditions:
///   - Dirichlet: { region: x_min, value: { Constant: 1.0 } }
///   - Outflow: { region: { Face: { axis: 0, side: Upper } } }
/// ```
///
/// A region is given by its name or by its variant; see
/// [`BoundaryRegionSpec`].
#[non_exhaustive]
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
pub enum BoundaryConditionSpec {
    /// A [`Dirichlet`] condition holding `value` on `region`.
    Dirichlet {
        /// Boundary region the condition acts on.
        region: BoundaryRegionSpec,
        /// Value held on the region.
        value: BoundaryValueSpec,
    },
    /// A [`Neumann`] condition of outward derivative `flux` on `region`.
    Neumann {
        /// Boundary region the condition acts on.
        region: BoundaryRegionSpec,
        /// Outward derivative on the region.
        flux: BoundaryValueSpec,
    },
    /// A [`Robin`] condition on `region`.
    Robin {
        /// Boundary region the condition acts on.
        region: BoundaryRegionSpec,
        /// Coefficient of the value.
        alpha: f64,
        /// Coefficient of the outward derivative.
        beta: f64,
        /// Right-hand side.
        gamma: BoundaryValueSpec,
    },
    /// An [`Outflow`] condition on `region`.
    Outflow {
        /// Boundary region the condition acts on.
        region: BoundaryRegionSpec,
    },
    /// A [`DanckwertsInlet`] on `region`.
    DanckwertsInlet {
        /// Axial dispersion coefficient.
        dispersion: f64,
        /// Interstitial velocity.
        velocity: f64,
        /// Context variable that holds the feed concentration.
        feed_variable: ContextVariable,
        /// Boundary region the condition acts on; the lower face of axis 0 if
        /// it is not given.
        region: Option<BoundaryRegionSpec>,
    },
    /// A [`DanckwertsOutlet`] on `region`.
    DanckwertsOutlet {
        /// Boundary region the condition acts on; the upper face of axis 0 if
        /// it is not given.
        region: Option<BoundaryRegionSpec>,
    },
    /// An [`InjectionInlet`] following `profile`.
    InjectionInlet {
        /// Injection profile in time.
        profile: TemporalInjection,
    },
}

impl BoundaryConditionSpec {
    /// The condition this spec describes, on a region of `mesh`.
    ///
    /// # Errors
    ///
    /// `OxiflowError::InvalidDomain` if `mesh` has no region of the given
    /// name;
    /// `OxiflowError::ExternalData` if a tabulated value has fewer than two
    /// points or its `t` are not strictly ascending.
    pub(crate) fn into_condition(
        self,
        mesh: &dyn Mesh,
    ) -> Result<Box<dyn BoundaryCondition>, OxiflowError> {
        Ok(match self {
            Self::Dirichlet { region, value } => {
                Box::new(Dirichlet::prescribed(region.on(mesh)?, value.into_value()?))
            }
            Self::Neumann { region, flux } => {
                Box::new(Neumann::prescribed(region.on(mesh)?, flux.into_value()?))
            }
            Self::Robin {
                region,
                alpha,
                beta,
                gamma,
            } => Box::new(Robin::prescribed(
                region.on(mesh)?,
                alpha,
                beta,
                gamma.into_value()?,
            )),
            Self::Outflow { region } => Box::new(Outflow::new(region.on(mesh)?)),
            Self::DanckwertsInlet {
                dispersion,
                velocity,
                feed_variable,
                region,
            } => {
                let inlet = DanckwertsInlet::new(dispersion, velocity, feed_variable);
                Box::new(match region {
                    Some(region) => inlet.on(region.on(mesh)?),
                    None => inlet,
                })
            }
            Self::DanckwertsOutlet { region } => {
                let outlet = DanckwertsOutlet::new();
                Box::new(match region {
                    Some(region) => outlet.on(region.on(mesh)?),
                    None => outlet,
                })
            }
            Self::InjectionInlet { profile } => Box::new(InjectionInlet::new(profile)),
        })
    }
}

impl BoundaryValueSpec {
    /// The value this spec describes: a constant and an expression keep their
    /// form, any other becomes a function of time.
    fn into_value(self) -> Result<PrescribedValue, OxiflowError> {
        Ok(match self {
            Self::Constant(value) => PrescribedValue::Constant(value),
            Self::Profile(profile) => {
                PrescribedValue::OfTime(Arc::new(move |t| profile.evaluate(t)))
            }
            Self::Tabulated {
                points,
                interpolation,
            } => {
                let series =
                    TabulatedSeries::new("BoundaryValueSpec::Tabulated", points, interpolation)?;
                PrescribedValue::OfTime(Arc::new(move |t| series.value_at(t)))
            }
            Self::Expression(expression) => expression.into(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{BoundaryRegion, FaceSide, UniformGrid1D};

    const LOWER: BoundaryRegion = BoundaryRegion::Face {
        axis: 0,
        side: FaceSide::Lower,
    };

    fn grid() -> UniformGrid1D {
        UniformGrid1D::new(3, 0.0, 1.0).unwrap()
    }

    #[test]
    fn a_condition_is_placed_on_the_region_its_name_designates() {
        let outflow = |region: &str| BoundaryConditionSpec::Outflow {
            region: region.into(),
        };
        let condition = outflow("x_min").into_condition(&grid()).unwrap();
        assert_eq!(condition.region(), Some(LOWER));
        assert!(matches!(
            outflow("inlet").into_condition(&grid()),
            Err(OxiflowError::InvalidDomain(_))
        ));
    }

    #[test]
    fn a_tabulated_value_needs_ordered_points() {
        let spec = BoundaryConditionSpec::Dirichlet {
            region: LOWER.into(),
            value: BoundaryValueSpec::Tabulated {
                points: vec![(1.0, 0.0), (0.0, 1.0)],
                interpolation: Interpolation::Linear,
            },
        };
        let Err(OxiflowError::ExternalData(message)) = spec.into_condition(&grid()) else {
            panic!("an unordered series must be refused");
        };
        assert!(
            message.starts_with("BoundaryValueSpec::Tabulated"),
            "{message}"
        );
    }

    /// Goes with the alias, in v0.20.0.
    #[test]
    #[allow(deprecated)]
    fn the_former_name_still_builds_a_condition() {
        let value = TimeFunctionSpec::Constant(1.0);
        let spec = BoundaryConditionSpec::Neumann {
            region: LOWER.into(),
            flux: value,
        };
        assert!(spec.into_condition(&grid()).is_ok());
    }

    #[test]
    fn every_condition_builds() {
        let specs = [
            BoundaryConditionSpec::Dirichlet {
                region: LOWER.into(),
                value: BoundaryValueSpec::Constant(1.0),
            },
            BoundaryConditionSpec::Dirichlet {
                region: LOWER.into(),
                value: BoundaryValueSpec::Profile(TemporalInjection::SustainedStep {
                    start: 0.0,
                    concentration: 1.0,
                }),
            },
            BoundaryConditionSpec::Neumann {
                region: LOWER.into(),
                flux: BoundaryValueSpec::Constant(0.0),
            },
            BoundaryConditionSpec::Neumann {
                region: LOWER.into(),
                flux: BoundaryValueSpec::Expression(Expression::Coord(0)),
            },
            BoundaryConditionSpec::Robin {
                region: LOWER.into(),
                alpha: 1.0,
                beta: 2.0,
                gamma: BoundaryValueSpec::Constant(3.0),
            },
            BoundaryConditionSpec::Outflow {
                region: LOWER.into(),
            },
            BoundaryConditionSpec::DanckwertsInlet {
                dispersion: 1e-3,
                velocity: 0.1,
                feed_variable: ContextVariable::Time,
                region: Some(LOWER.into()),
            },
            BoundaryConditionSpec::DanckwertsOutlet { region: None },
            BoundaryConditionSpec::InjectionInlet {
                profile: TemporalInjection::SustainedStep {
                    start: 0.0,
                    concentration: 1.0,
                },
            },
        ];
        for spec in specs {
            assert!(spec.into_condition(&grid()).is_ok());
        }
    }

    #[cfg(feature = "serde")]
    #[test]
    fn values_read_from_their_description() {
        let read = |json: &str| serde_json::from_str::<BoundaryValueSpec>(json).unwrap();
        assert_eq!(
            read(r#"{ "Constant": 2.0 }"#),
            BoundaryValueSpec::Constant(2.0)
        );
        assert_eq!(
            read(
                r#"{ "Profile": { "Gaussian": { "center": 5.0, "width": 1.0, "peak_concentration": 2.0 } } }"#
            ),
            BoundaryValueSpec::Profile(TemporalInjection::Gaussian {
                center: 5.0,
                width: 1.0,
                peak_concentration: 2.0
            })
        );
        assert_eq!(
            read(
                r#"{ "Tabulated": { "points": [[0.0, 0.0], [10.0, 1.0]], "interpolation": "Linear" } }"#
            ),
            BoundaryValueSpec::Tabulated {
                points: vec![(0.0, 0.0), (10.0, 1.0)],
                interpolation: Interpolation::Linear
            }
        );
        assert_eq!(
            read(r#"{ "Expression": { "Mul": [ { "Constant": 0.5 }, { "Coord": 1 } ] } }"#),
            BoundaryValueSpec::Expression(0.5 * Expression::Coord(1))
        );
    }

    #[cfg(feature = "serde")]
    #[test]
    fn danckwerts_conditions_read_their_parameters_and_their_region() {
        use crate::boundary::BoundaryData;
        use crate::context::{compute::ComputeContext, value::ContextValue};

        let upper = BoundaryRegion::Face {
            axis: 0,
            side: FaceSide::Upper,
        };
        let condition = |json: &str| {
            let spec: BoundaryConditionSpec = serde_json::from_str(json).unwrap();
            spec.into_condition(&grid())
        };
        let inlet = |region: &str| {
            condition(&format!(
                r#"{{ "DanckwertsInlet": {{ "dispersion": 1e-6, "velocity": 1e-3,
                "feed_variable": {{ "External": {{ "name": "feed" }} }}{region} }} }}"#
            ))
        };
        let outlet =
            |region: &str| condition(&format!(r#"{{ "DanckwertsOutlet": {{ {region} }} }}"#));
        for (read, expected) in [
            (inlet(""), LOWER),
            (inlet(r#", "region": "x_max""#), upper),
            (
                inlet(r#", "region": { "Face": { "axis": 0, "side": "Upper" } }"#),
                upper,
            ),
            (outlet(""), upper),
            (outlet(r#""region": "x_min""#), LOWER),
            (
                outlet(r#""region": { "Face": { "axis": 0, "side": "Lower" } }"#),
                LOWER,
            ),
        ] {
            assert_eq!(read.unwrap().region(), Some(expected));
        }
        assert!(matches!(
            inlet(r#", "region": "inlet""#),
            Err(OxiflowError::InvalidDomain(_))
        ));
        assert!(matches!(
            outlet(r#""region": "outlet""#),
            Err(OxiflowError::InvalidDomain(_))
        ));

        let feed = ContextVariable::External {
            name: "feed".into(),
        };
        let mut ctx = ComputeContext::new(0.0, 0.1);
        ctx.insert(feed, ContextValue::Scalar(2.0));
        assert_eq!(
            inlet("").unwrap().data(&[0.0], &ctx).unwrap(),
            Some(BoundaryData::Robin {
                alpha: 1e-3,
                beta: 1e-6,
                gamma: 1e-3 * 2.0
            })
        );
    }

    #[cfg(feature = "serde")]
    #[test]
    fn a_dirichlet_condition_reads_its_region_and_value() {
        let json = r#"{ "Dirichlet": { "region": { "Face": { "axis": 0, "side": "Lower" } }, "value": { "Constant": 1.0 } } }"#;
        let BoundaryConditionSpec::Dirichlet { region, value } =
            serde_json::from_str::<BoundaryConditionSpec>(json).unwrap()
        else {
            panic!("expected a Dirichlet condition");
        };
        assert_eq!(region, LOWER.into());
        assert_eq!(value, BoundaryValueSpec::Constant(1.0));
    }
}
