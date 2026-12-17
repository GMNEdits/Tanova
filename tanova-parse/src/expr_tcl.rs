//! Compatibility wrapper around the kernel's pure TCL expression evaluator.
//!
//! The implementation lives in `tanova-kernel::expr` so live per-frame
//! resolution can use it without a dependency cycle. This module keeps the
//! historical `tanova_parse` API and maps kernel errors into [`ParseError`].

use crate::ParseError;
pub use tanova_kernel::TclEvalEnv;

fn map_expr_error(error: tanova_kernel::ExprError) -> ParseError {
    ParseError::Expr {
        expr: error.expr,
        message: error.message,
    }
}

/// Evaluates a TCL/Nuke math expression.
pub fn eval_tcl_expr(expr: &str, ctx: &TclEvalEnv) -> Result<f64, ParseError> {
    tanova_kernel::eval_tcl_expr(expr, ctx).map_err(map_expr_error)
}

/// Expands bracketed TCL substitutions inside a string (paths, labels, ...).
pub fn expand_tcl_string(text: &str, ctx: &TclEvalEnv) -> Result<String, ParseError> {
    tanova_kernel::expand_tcl_string(text, ctx).map_err(map_expr_error)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ternary_uses_frame_and_knob_substitutions() {
        let mut ctx = TclEvalEnv::with_frame(50.0);
        ctx.set_knob("Grade1.mix", 0.75);
        assert!(
            (eval_tcl_expr("frame > 100 ? [value Grade1.mix] * 2 : 0.5", &ctx).unwrap() - 0.5)
                .abs()
                < 1e-9
        );

        ctx.frame = 120.0;
        assert!(
            (eval_tcl_expr("frame > 100 ? [value Grade1.mix] * 2 : 0.5", &ctx).unwrap() - 1.5)
                .abs()
                < 1e-9
        );
    }

    #[test]
    fn precedence_and_unary_operators_follow_math_rules() {
        let ctx = TclEvalEnv::new();
        assert_eq!(eval_tcl_expr("1 + 2 * 3", &ctx).unwrap(), 7.0);
        assert_eq!(eval_tcl_expr("(1 + 2) * 3", &ctx).unwrap(), 9.0);
        assert_eq!(eval_tcl_expr("-2 * -3", &ctx).unwrap(), 6.0);
        assert_eq!(eval_tcl_expr("!(1 == 2)", &ctx).unwrap(), 1.0);
        assert_eq!(eval_tcl_expr("7 % 4", &ctx).unwrap(), 3.0);
    }

    #[test]
    fn string_expansion_replaces_getenv_and_frame() {
        let mut ctx = TclEvalEnv::with_frame(12.0);
        ctx.set_env("SHOW", "hero");
        assert_eq!(
            expand_tcl_string("/renders/[getenv SHOW]/frame_[frame].exr", &ctx).unwrap(),
            "/renders/hero/frame_12.exr"
        );
    }
}
