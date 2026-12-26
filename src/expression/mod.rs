//! # Module `expression`
//!
//! Functions of space and time written as data
//! ([DD-072](https://github.com/biface/oxiflow/issues/215),
//! [#275](https://github.com/biface/oxiflow/issues/275)).
//!
//! A Rust closure has no serialisable form. An [`Expression`] is a tree of
//! operations instead: it can be read from a file, compared and printed, and
//! what it depends on is known without evaluating it. Closures remain the
//! faster way for a function written in code.
//!
//! ## Evaluation
//!
//! Every operation is the one of `f64`, called with the same arguments as in
//! the equivalent closure, so the result has the same bits. One case differs:
//! in a closure, the compiler may replace `powf` with a constant exponent by
//! another operation, `x.powf(2.0)` by `x * x` for instance, which can change
//! the last bit. [`Expression::powi`] is not concerned.
//!
//! A result that is not finite stops the evaluation at the operation that
//! produces it, and never reaches the caller; see [`ExpressionError`]. Its
//! two causes are not the same:
//!
//! | | Example | What to do |
//! |---|---|---|
//! | The operation is not defined | 1/0, √(−1), ln 0 | the function has no value there |
//! | The value exceeds an `f64` | exp(710) | write the function differently |
//!
//! A steep front 1/(1 + exp(u)), for instance, exceeds the range from
//! u = 710 on, where ½·(1 − tanh(u/2)), the same function, does not.
//!
//! As in a closure, a value too small for an `f64` becomes 0 without an
//! error: exp(−800), the tail of a Gaussian. An operation that enlarges it
//! afterwards then starts from 0: exp(−800)^0.01 gives 0, not 3.4e-4.
//!
//! ## Cost
//!
//! The tree is walked at every evaluation. Each term and each operation adds
//! about 2.3 ns to the time of the equivalent closure, so the ratio depends on
//! the function: it is highest when the arithmetic itself costs least.
//! Measured on one point, on an Intel Core i5-1335U:
//!
//! | Function | Terms and operations | Closure | Expression | Ratio |
//! |---|---|---|---|---|
//! | 1 + 0.5·x | 5 | 1.6 ns | 13.2 ns | 8 |
//! | 4·x·(1 − x) | 7 | 1.3 ns | 16.7 ns | 13 |
//! | 2·exp(−((x − 0.5)/0.1)²) | 10 | 5.1 ns | 28.9 ns | 6 |
//!
//! The benchmark gives these times on another machine:
//! `cargo bench --bench oxiflow_parallel -- expression_evaluation`.

mod error;

pub use error::ExpressionError;

use crate::context::error::OxiflowError;

/// A function of position and time, as a tree of operations.
///
/// Built in code with the operators and the methods of `f64`, or read from a
/// file.
///
/// # Examples
///
/// ```rust
/// use oxiflow::expression::Expression;
///
/// // A parabolic profile along y that grows with time.
/// let y = Expression::Coord(1);
/// let profile = 4.0 * y.clone() * (1.0 - y) * (Expression::Time / 10.0);
///
/// assert_eq!(profile.evaluate(&[0.0, 0.5], 5.0)?, 0.5);
/// assert_eq!(profile.highest_axis(), Some(1));
/// assert!(profile.reads_time());
/// # Ok::<(), oxiflow::context::OxiflowError>(())
/// ```
///
/// With the `serde` feature, an operation is written as its name around its
/// operands:
///
/// ```text
/// Add: [ { Constant: 1.0 }, { Mul: [ { Constant: 0.5 }, Time ] } ]
/// ```
///
/// A reader may limit the nesting: `serde_json` stops at 128 levels, a chain
/// of 63 additions. A tree built in code has no such limit, except the stack,
/// since the evaluation is recursive.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
pub enum Expression {
    /// A number. A NaN or an infinity is refused when it is evaluated.
    Constant(f64),
    /// The time t.
    Time,
    /// The Cartesian coordinate of the position on this axis, counted from 0,
    /// as [`Mesh::coordinates`](crate::mesh::Mesh::coordinates) gives it.
    Coord(usize),
    /// a + b
    Add(Box<Expression>, Box<Expression>),
    /// a − b
    Sub(Box<Expression>, Box<Expression>),
    /// a × b
    Mul(Box<Expression>, Box<Expression>),
    /// a ÷ b
    Div(Box<Expression>, Box<Expression>),
    /// The smaller of a and b.
    Min(Box<Expression>, Box<Expression>),
    /// The larger of a and b.
    Max(Box<Expression>, Box<Expression>),
    /// −a
    Neg(Box<Expression>),
    /// a to an integer power, `f64::powi`.
    Powi(Box<Expression>, i32),
    /// a to a real power, `f64::powf`. A negative a is accepted only when the
    /// exponent has an integer value.
    Powf(Box<Expression>, Box<Expression>),
    /// √a
    Sqrt(Box<Expression>),
    /// Exponential of a.
    Exp(Box<Expression>),
    /// Natural logarithm of a.
    Ln(Box<Expression>),
    /// Sine of a, in radians.
    Sin(Box<Expression>),
    /// Cosine of a, in radians.
    Cos(Box<Expression>),
    /// Tangent of a, in radians.
    Tan(Box<Expression>),
    /// Hyperbolic tangent of a.
    Tanh(Box<Expression>),
    /// Absolute value of a.
    Abs(Box<Expression>),
}

impl Expression {
    /// Value at the position `x` and the time `t`.
    ///
    /// # Errors
    ///
    /// [`OxiflowError::Expression`], with the [`ExpressionError`] of the first
    /// operation that has no finite value, or of a term that cannot be read.
    pub fn evaluate(&self, x: &[f64], t: f64) -> Result<f64, OxiflowError> {
        self.value(x, t).map_err(|error| OxiflowError::Expression {
            place: None,
            error: *error,
        })
    }

    /// Whether the value depends on the time.
    ///
    /// Read from the terms of the tree: `0.0 * Time` does depend on it.
    pub fn reads_time(&self) -> bool {
        matches!(self, Self::Time) || self.operands().into_iter().flatten().any(Self::reads_time)
    }

    /// Highest axis among the coordinates read, `None` if the value does not
    /// depend on the position.
    pub fn highest_axis(&self) -> Option<usize> {
        match self {
            Self::Coord(axis) => Some(*axis),
            _ => self
                .operands()
                .into_iter()
                .flatten()
                .filter_map(Self::highest_axis)
                .max(),
        }
    }

    /// Checks that a position in `dimension` coordinates has all those the
    /// expression reads.
    ///
    /// # Errors
    ///
    /// [`OxiflowError::Expression`] with [`ExpressionError::UnknownAxis`].
    pub fn check_dimension(&self, dimension: usize) -> Result<(), OxiflowError> {
        match self.highest_axis() {
            Some(axis) if axis >= dimension => Err(OxiflowError::Expression {
                place: None,
                error: ExpressionError::UnknownAxis { axis, dimension },
            }),
            _ => Ok(()),
        }
    }

    /// The expressions this one is built on.
    fn operands(&self) -> [Option<&Self>; 2] {
        match self {
            Self::Constant(_) | Self::Time | Self::Coord(_) => [None, None],
            Self::Add(a, b)
            | Self::Sub(a, b)
            | Self::Mul(a, b)
            | Self::Div(a, b)
            | Self::Min(a, b)
            | Self::Max(a, b)
            | Self::Powf(a, b) => [Some(a), Some(b)],
            Self::Neg(a)
            | Self::Powi(a, _)
            | Self::Sqrt(a)
            | Self::Exp(a)
            | Self::Ln(a)
            | Self::Sin(a)
            | Self::Cos(a)
            | Self::Tan(a)
            | Self::Tanh(a)
            | Self::Abs(a) => [Some(a), None],
        }
    }

    /// Evaluation proper. The error is boxed to keep the `Result` of every
    /// level of the recursion as small as a number.
    ///
    /// Operands are finite at every level, so a result that is not finite
    /// comes from the operation itself.
    fn value(&self, x: &[f64], t: f64) -> Result<f64, Box<ExpressionError>> {
        let result = match self {
            Self::Constant(value) => return finite_term("constant", *value),
            Self::Time => return finite_term("time", t),
            Self::Coord(axis) => match x.get(*axis) {
                Some(value) => return finite_term("coordinate", *value),
                None => {
                    return Err(Box::new(ExpressionError::UnknownAxis {
                        axis: *axis,
                        dimension: x.len(),
                    }))
                }
            },
            Self::Add(a, b) => a.value(x, t)? + b.value(x, t)?,
            Self::Sub(a, b) => a.value(x, t)? - b.value(x, t)?,
            Self::Mul(a, b) => a.value(x, t)? * b.value(x, t)?,
            Self::Div(a, b) => a.value(x, t)? / b.value(x, t)?,
            Self::Min(a, b) => a.value(x, t)?.min(b.value(x, t)?),
            Self::Max(a, b) => a.value(x, t)?.max(b.value(x, t)?),
            Self::Neg(a) => -a.value(x, t)?,
            Self::Powi(a, n) => a.value(x, t)?.powi(*n),
            Self::Powf(a, b) => a.value(x, t)?.powf(b.value(x, t)?),
            Self::Sqrt(a) => a.value(x, t)?.sqrt(),
            Self::Exp(a) => a.value(x, t)?.exp(),
            Self::Ln(a) => a.value(x, t)?.ln(),
            Self::Sin(a) => a.value(x, t)?.sin(),
            Self::Cos(a) => a.value(x, t)?.cos(),
            Self::Tan(a) => a.value(x, t)?.tan(),
            Self::Tanh(a) => a.value(x, t)?.tanh(),
            Self::Abs(a) => a.value(x, t)?.abs(),
        };
        if result.is_finite() {
            Ok(result)
        } else {
            Err(self.failure(x, t))
        }
    }

    /// Why this operation has no finite value, its operands having one.
    #[cold]
    fn failure(&self, x: &[f64], t: f64) -> Box<ExpressionError> {
        let mut operands = Vec::with_capacity(2);
        let mut computed_zero = false;
        for operand in self.operands().into_iter().flatten() {
            match operand.value(x, t) {
                Ok(value) => {
                    computed_zero |= value == 0.0 && operand.operands()[0].is_some();
                    operands.push(value);
                }
                Err(error) => return error,
            }
        }
        // The exponent of an integer power is a number, not an expression.
        if let Self::Powi(_, n) = self {
            operands.push(f64::from(*n));
        }
        let (operation, defined) = match (self, operands.as_slice()) {
            (Self::Div(..), &[_, b]) => ("division", b != 0.0),
            (Self::Powi(..), &[a, _]) => ("integer power", a != 0.0),
            (Self::Powf(..), &[a, b]) => ("real power", a > 0.0 || (a < 0.0 && b.fract() == 0.0)),
            (Self::Sqrt(_), _) => ("square root", false),
            (Self::Ln(_), _) => ("natural logarithm", false),
            (Self::Add(..), _) => ("addition", true),
            (Self::Sub(..), _) => ("subtraction", true),
            (Self::Mul(..), _) => ("multiplication", true),
            (Self::Exp(_), _) => ("exponential", true),
            // Bounded, or finite for every finite operand.
            _ => ("operation", true),
        };
        Box::new(if defined {
            ExpressionError::OutOfRange {
                operation,
                operands,
            }
        } else {
            ExpressionError::Undefined {
                operation,
                operands,
                computed_zero,
            }
        })
    }
}

fn finite_term(term: &'static str, value: f64) -> Result<f64, Box<ExpressionError>> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(Box::new(ExpressionError::NotFinite { term, value }))
    }
}

// ── Construction in code ──────────────────────────────────────────────────────

impl From<f64> for Expression {
    fn from(value: f64) -> Self {
        Self::Constant(value)
    }
}

/// The methods of `f64`, under the same names.
macro_rules! functions {
    ($($(#[$doc:meta])* $name:ident => $variant:ident),* $(,)?) => {
        impl Expression {
            $($(#[$doc])*
            pub fn $name(self) -> Self {
                Self::$variant(Box::new(self))
            })*
        }
    };
}

functions! {
    /// √self
    sqrt => Sqrt,
    /// Exponential.
    exp => Exp,
    /// Natural logarithm.
    ln => Ln,
    /// Sine, in radians.
    sin => Sin,
    /// Cosine, in radians.
    cos => Cos,
    /// Tangent, in radians.
    tan => Tan,
    /// Hyperbolic tangent.
    tanh => Tanh,
    /// Absolute value.
    abs => Abs,
}

impl Expression {
    /// Integer power.
    pub fn powi(self, n: i32) -> Self {
        Self::Powi(Box::new(self), n)
    }

    /// Real power.
    pub fn powf(self, exponent: impl Into<Expression>) -> Self {
        Self::Powf(Box::new(self), Box::new(exponent.into()))
    }

    /// The smaller of the two.
    pub fn min(self, other: impl Into<Expression>) -> Self {
        Self::Min(Box::new(self), Box::new(other.into()))
    }

    /// The larger of the two.
    pub fn max(self, other: impl Into<Expression>) -> Self {
        Self::Max(Box::new(self), Box::new(other.into()))
    }
}

/// `Expression op Expression`, `Expression op f64` and `f64 op Expression`.
macro_rules! operators {
    ($($operator:ident $method:ident),*) => {$(
        impl<T: Into<Expression>> std::ops::$operator<T> for Expression {
            type Output = Expression;
            fn $method(self, other: T) -> Expression {
                Expression::$operator(Box::new(self), Box::new(other.into()))
            }
        }

        impl std::ops::$operator<Expression> for f64 {
            type Output = Expression;
            fn $method(self, other: Expression) -> Expression {
                Expression::$operator(Box::new(self.into()), Box::new(other))
            }
        }
    )*};
}

operators!(Add add, Sub sub, Mul mul, Div div);

impl std::ops::Neg for Expression {
    type Output = Expression;
    fn neg(self) -> Expression {
        Expression::Neg(Box::new(self))
    }
}

#[cfg(test)]
mod tests {
    use super::Expression::{Coord, Time};
    use super::*;

    fn number(value: f64) -> Expression {
        value.into()
    }

    /// Value of an expression that reads neither position nor time.
    fn value(e: Expression) -> f64 {
        e.evaluate(&[], 0.0).unwrap()
    }

    fn error(e: Expression) -> ExpressionError {
        match e.evaluate(&[], 0.0) {
            Err(OxiflowError::Expression { error, .. }) => error,
            other => panic!("expected an expression error, got {other:?}"),
        }
    }

    #[test]
    fn every_operation_has_its_exact_value() {
        use std::f64::consts::{E, PI};
        let cases = [
            (number(1.5) + 2.0, 3.5),
            (number(1.5) - 2.0, -0.5),
            (number(1.5) * 2.0, 3.0),
            (number(1.5) / 2.0, 0.75),
            (-number(1.5), -1.5),
            (number(3.0).min(2.0), 2.0),
            (number(3.0).max(2.0), 3.0),
            (number(-3.0).abs(), 3.0),
            (number(-2.0).powi(3), -8.0),
            (number(2.0).powi(-2), 0.25),
            (number(4.0).powf(1.5), 8.0),
            (number(-8.0).powf(3.0), -512.0),
            (number(9.0).sqrt(), 3.0),
            (number(1.0).exp(), E),
            (number(1.0).ln(), 0.0),
            (number(PI / 2.0).sin(), 1.0),
            (number(PI).cos(), -1.0),
            (number(0.0).tan(), 0.0),
            (number(0.0).tanh(), 0.0),
            (number(1.0).tan(), 1.0_f64.sin() / 1.0_f64.cos()),
            (number(3.0_f64.ln() / 2.0).tanh(), 0.5),
        ];
        for (expression, exact) in cases {
            let text = format!("{expression:?}");
            let got = value(expression);
            assert!((got - exact).abs() <= 4e-16 * exact.abs(), "{text}: {got}");
        }
    }

    #[test]
    fn operators_keep_the_order_of_a_number_on_the_left() {
        assert_eq!(value(1.0 - number(3.0)), -2.0);
        assert_eq!(value(1.0 / number(4.0)), 0.25);
        assert_eq!(value(1.0 + number(4.0)), 5.0);
        assert_eq!(value(2.0 * number(4.0)), 8.0);
    }

    #[test]
    fn an_undefined_operation_names_itself_and_its_operands() {
        let cases = [
            (number(1.0) / 0.0, "division", vec![1.0, 0.0]),
            (number(0.0) / 0.0, "division", vec![0.0, 0.0]),
            (number(-1.0).sqrt(), "square root", vec![-1.0]),
            (number(0.0).ln(), "natural logarithm", vec![0.0]),
            (number(-2.0).ln(), "natural logarithm", vec![-2.0]),
            (number(-8.0).powf(0.5), "real power", vec![-8.0, 0.5]),
            (number(0.0).powf(-0.5), "real power", vec![0.0, -0.5]),
            (number(0.0).powf(-2.0), "real power", vec![0.0, -2.0]),
            (number(0.0).powi(-1), "integer power", vec![0.0, -1.0]),
            // A computed operand that is not zero raises no doubt.
            ((number(1.0) - 2.0).sqrt(), "square root", vec![-1.0]),
        ];
        for (expression, operation, operands) in cases {
            // Refused where it occurs, even inside a larger expression that
            // would make it finite again: 1/∞ is 0.
            let failure = error(1.0 / expression);
            assert_eq!(
                failure,
                ExpressionError::Undefined {
                    operation,
                    operands,
                    computed_zero: false
                }
            );
            assert!(!failure.to_string().contains("too small"), "{failure}");
        }
        assert_eq!(
            error(number(1.0) / 0.0).to_string(),
            "division is not defined for 1.0 and 0.0"
        );
    }

    #[test]
    fn a_value_beyond_f64_is_out_of_range_not_undefined() {
        let cases = [
            (number(710.0).exp(), "exponential"),
            (number(1e200) * 1e200, "multiplication"),
            (number(1e200) / 1e-200, "division"),
            (number(f64::MAX) + f64::MAX, "addition"),
            (number(-f64::MAX) - f64::MAX, "subtraction"),
            (number(1e200).powi(2), "integer power"),
            (number(-1e200).powf(3.0), "real power"),
        ];
        for (expression, name) in cases {
            // 1/∞ would be 0, a finite and wrong value.
            let failure = error(1.0 / expression);
            assert!(
                matches!(failure, ExpressionError::OutOfRange { operation, .. } if operation == name),
                "{failure}"
            );
            assert!(failure.to_string().contains("range of f64"), "{failure}");
        }
    }

    #[test]
    fn a_refused_zero_that_was_computed_is_reported_as_such() {
        let failure = error(number(-800.0).exp().ln());
        assert!(matches!(
            failure,
            ExpressionError::Undefined {
                computed_zero: true,
                ..
            }
        ));
        assert!(failure.to_string().contains("too small"), "{failure}");
    }

    #[test]
    fn a_steep_front_written_with_tanh_stays_in_range() {
        let front = |u: f64| 0.5 * (1.0 - (number(u) / 2.0).tanh());
        assert_eq!(value(front(-1e4)), 1.0);
        assert_eq!(value(front(1e4)), 0.0);
        let logistic = 1.0 / (1.0 + number(1.5).exp());
        assert!((value(front(1.5)) - value(logistic)).abs() < 1e-15);
    }

    #[test]
    fn terms_that_are_not_finite_are_refused() {
        for bad in [f64::NAN, f64::INFINITY] {
            // 1/∞ is finite: only the term itself shows the problem.
            assert!(matches!(
                error(1.0 / number(bad)),
                ExpressionError::NotFinite {
                    term: "constant",
                    ..
                }
            ));
            assert!(Time.evaluate(&[], bad).is_err());
            assert!(Coord(0).evaluate(&[bad], 0.0).is_err());
        }
    }

    #[test]
    fn what_an_expression_reads_is_known_without_evaluating_it() {
        let e = (Coord(0) * Coord(2)).sin() + number(1.0).powf(Time);
        assert_eq!(e.highest_axis(), Some(2));
        assert!(e.reads_time());
        let constant = number(1.0) + 2.0;
        assert_eq!(constant.highest_axis(), None);
        assert!(!constant.reads_time() && !Coord(0).exp().reads_time());

        assert!(e.check_dimension(3).is_ok());
        assert!(constant.check_dimension(0).is_ok());
        assert!(matches!(
            e.check_dimension(2),
            Err(OxiflowError::Expression {
                error: ExpressionError::UnknownAxis {
                    axis: 2,
                    dimension: 2
                },
                ..
            })
        ));
        assert!(matches!(
            Coord(1).evaluate(&[0.0], 0.0),
            Err(OxiflowError::Expression {
                error: ExpressionError::UnknownAxis {
                    axis: 1,
                    dimension: 1
                },
                ..
            })
        ));
    }

    #[test]
    fn values_have_the_bits_of_the_equivalent_closure() {
        type Function = fn(f64, f64) -> f64;
        let x = || Coord(0);
        let cases: [(Expression, Function); 6] = [
            (1.0 + 0.5 * x(), |x, _| 1.0 + 0.5 * x),
            (2.0 * (-((x() - 0.5) / 0.1).powi(2)).exp() * Time, |x, t| {
                2.0 * (-((x - 0.5) / 0.1).powi(2)).exp() * t
            }),
            ((3.0 * x()).sin() * (-Time).exp() + x().cos(), |x, t| {
                (3.0 * x).sin() * (-t).exp() + x.cos()
            }),
            ((x() + 1.0).powf(Time) - (x() + 1.0).ln().tanh(), |x, t| {
                (x + 1.0).powf(t) - (x + 1.0).ln().tanh()
            }),
            (
                x().sqrt().max(0.3).min(Time) / (1.0 + x().tan().abs()),
                |x, t| x.sqrt().max(0.3).min(t) / (1.0 + x.tan().abs()),
            ),
            (x().powi(-3) - x().powi(7), |x, _| x.powi(-3) - x.powi(7)),
        ];
        for (expression, closure) in cases {
            for i in 1..=10_000 {
                let (x, t) = (f64::from(i) * 7.3e-4, f64::from(i % 97) * 0.031);
                let got = expression.evaluate(&[x], t).unwrap();
                assert_eq!(got.to_bits(), closure(x, t).to_bits(), "{expression:?}");
            }
        }
    }

    #[cfg(feature = "serde")]
    #[test]
    fn every_variant_reads_from_its_description() {
        let read = |json: &str| serde_json::from_str::<Expression>(json).unwrap();
        assert_eq!(read(r#"{ "Constant": 2 }"#), number(2.0));
        assert_eq!(read(r#""Time""#), Time);
        assert_eq!(read(r#"{ "Coord": 1 }"#), Coord(1));
        assert_eq!(read(r#"{ "Powi": ["Time", -2] }"#), Time.powi(-2));

        type Binary = fn(Expression, Expression) -> Expression;
        let binary: [(&str, Binary); 7] = [
            ("Add", |a, b| a + b),
            ("Sub", |a, b| a - b),
            ("Mul", |a, b| a * b),
            ("Div", |a, b| a / b),
            ("Min", |a, b| a.min(b)),
            ("Max", |a, b| a.max(b)),
            ("Powf", |a, b| a.powf(b)),
        ];
        for (name, build) in binary {
            let json = format!(r#"{{ "{name}": ["Time", {{ "Coord": 0 }}] }}"#);
            assert_eq!(read(&json), build(Time, Coord(0)));
        }
        type Unary = fn(Expression) -> Expression;
        let unary: [(&str, Unary); 9] = [
            ("Neg", |a| -a),
            ("Sqrt", Expression::sqrt),
            ("Exp", Expression::exp),
            ("Ln", Expression::ln),
            ("Sin", Expression::sin),
            ("Cos", Expression::cos),
            ("Tan", Expression::tan),
            ("Tanh", Expression::tanh),
            ("Abs", Expression::abs),
        ];
        for (name, build) in unary {
            assert_eq!(
                read(&format!(r#"{{ "{name}": "Time" }}"#)),
                build(Time),
                "{name}"
            );
        }
        assert!(serde_json::from_str::<Expression>(r#"{ "Sinh": "Time" }"#).is_err());
        assert!(serde_json::from_str::<Expression>(r#"{ "Add": ["Time"] }"#).is_err());
    }
}
