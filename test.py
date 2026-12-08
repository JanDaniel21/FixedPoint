# Run with: streamlit run test.py
import numpy as np
import pandas as pd
import streamlit as st
import sympy as sp
from io import BytesIO

st.set_page_config(page_title="FPI Calculator", layout="wide")
x = sp.Symbol("x", real=True)


def evaluate(fn, value):
    result = float(fn(value))
    if not np.isfinite(result):
        raise ValueError("Function is undefined or non-finite at this value.")
    return result


col_input, col_output = st.columns([1, 3])
with col_input:
    with st.container(border=True):
        st.subheader("Input Fields")
        method = st.selectbox("Choose Method", ["Root-finding", "Minimization"])
        function_row = st.columns([0.45, 1.55])
        function_row[0].markdown("**f(x) =**")
        function_text = function_row[1].text_input(
            "Enter Function", value="x**2 - 2", label_visibility="collapsed",
            help="Examples: x**2 - 2, cos(x) - x, or (x - 3)**2.",
        )
        initial = st.number_input("Enter Initial Value", value=1.0, step=0.1, format="%.4f")
        tolerance = st.number_input("Enter Tolerance Value", value=0.02, min_value=0.00000001, step=0.01, format="%.8f")
        max_iterations = st.number_input("Maximum Iterations", min_value=1, max_value=1000, value=100, step=10)

try:
    expression = sp.sympify(function_text, locals={"x": x})
    if expression.free_symbols - {x}:
        raise ValueError("Please enter a function of x only.")
    function = sp.lambdify(x, expression, modules=["numpy"])
    target = expression if method == "Root-finding" else sp.diff(expression, x)
    target_fn = sp.lambdify(x, target, modules=["numpy"])
    target_derivative = sp.lambdify(x, sp.diff(target, x), modules=["numpy"])
    second_derivative = sp.lambdify(x, sp.diff(expression, x, 2), modules=["numpy"])

    values = []
    current = float(initial)
    converged = False
    if abs(evaluate(target_fn, current)) <= tolerance:
        values.append({"Iteration": 0, "x": current, "f(x)": evaluate(function, current), "Error": abs(evaluate(target_fn, current))})
        converged = True
    else:
        for iteration in range(1, int(max_iterations) + 1):
            residual = evaluate(target_fn, current)
            derivative = evaluate(target_derivative, current)
            if abs(derivative) < 1e-14:
                raise ValueError(f"Iteration stopped: derivative is zero at x = {current:.8g}.")
            next_x = current - residual / derivative
            if not np.isfinite(next_x):
                raise ValueError("Iteration produced a non-finite value.")
            error = abs(next_x - current)
            current = float(next_x)
            residual = abs(evaluate(target_fn, current))
            values.append({"Iteration": iteration, "x": current, "f(x)": evaluate(function, current), "Error": error})
            if error <= tolerance and residual <= tolerance:
                converged = True
                break

    results = pd.DataFrame(values)
    approximate = float(results.iloc[-1]["x"])
    result_y = evaluate(function, approximate)
    curvature = evaluate(second_derivative, approximate)

    with col_output:
        with st.container(border=True):
            st.header("Fixed Point Iteration Calculator")
            st.subheader("Function Graph")
            span = max(5.0, abs(approximate) * 0.5)
            graph_x = np.linspace(approximate - span, approximate + span, 400)
            graph_y = np.asarray(function(graph_x), dtype=float)
            if graph_y.ndim == 0:
                graph_y = np.full_like(graph_x, graph_y)
            graph_y[~np.isfinite(graph_y)] = np.nan
            st.line_chart(pd.DataFrame({"f(x)": graph_y}, index=graph_x), use_container_width=True)

            st.subheader("Conclusion")
            if converged:
                if method == "Minimization" and curvature <= 0:
                    st.warning("Stationary point found, but a local minimum was not confirmed (f″(x) ≤ 0).")
                else:
                    st.success("Converged within the selected tolerance.")
            else:
                st.warning("Maximum iterations reached before meeting the tolerance.")
            metric_cols = st.columns(3)
            metric_cols[0].metric("Iterations", int(results.iloc[-1]["Iteration"]))
            metric_cols[1].metric("Tolerance", f"{tolerance:g}")
            metric_cols[2].metric("Approximate Root" if method == "Root-finding" else "Approximate Minimizer", f"{approximate:.8g}")
            st.write(f"f(x) = {result_y:.8g}")

        with st.container(border=True):
            st.subheader("Table of Values")
            st.dataframe(results, use_container_width=True, hide_index=True)
            excel_buffer = BytesIO()
            results.to_excel(excel_buffer, index=False, engine="openpyxl", sheet_name="Results")
            st.download_button(
                "Download Excel File", data=excel_buffer.getvalue(),
                file_name="fpi_results.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
except Exception as error:
    with col_output:
        with st.container(border=True):
            st.header("Fixed Point Iteration Calculator")
            st.error(f"Could not calculate the result: {error}")
            st.caption("Check the function and initial value. Use ** for powers, such as x**2.")

