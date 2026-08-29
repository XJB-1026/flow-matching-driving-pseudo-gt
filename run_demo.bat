@echo off
setlocal
python demos\01_inspect_sample.py || goto :error
python demos\02_trace_tensor_shapes.py || goto :error
python demos\03_anchor_best_of_a.py || goto :error
python demos\04_flow_bridge.py || goto :error
python demos\05_euler_integration.py || goto :error
python demos\06_rule_loss_unit_test.py || goto :error
echo.
echo Core demonstrations completed. See outputs\demo\
exit /b 0
:error
echo A command failed. Please check the Python environment.
exit /b 1
