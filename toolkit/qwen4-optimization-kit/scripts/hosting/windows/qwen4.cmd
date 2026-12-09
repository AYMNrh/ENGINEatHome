@echo off
rem Manual control of the Qwen4 host on Windows (no Task Scheduler needed). Edit the four paths once.
rem   qwen4 up MODE        start a mode in the background      (MODE = dual-fast | single-fast | single-long | single-quality)
rem   qwen4 switch MODE    transactional switch (stop, verify GPU memory released, start; restore the old mode on failure)
rem   qwen4 down           stop the engines of the current mode and verify GPU memory release
rem   qwen4 status         mode, instances, health, per-GPU memory
rem   qwen4 gateway        run the gateway in this window (Ctrl+C stops it)
rem   qwen4 stop-all       down + end the scheduled tasks (if registered)
setlocal
set KIT=D:\qwen4\kit
set PY=python
set BACKEND_KEY=D:\qwen4\secrets\backend-key.txt
set GATEWAY=D:\qwen4\gateway.json
set LOG_DIR=%KIT%\logs
set MODES=%KIT%\skills\multi-gpu-optimization\profiles\example-configurations
set MS="%PY%" "%KIT%\scripts\launch\multi_serve.py"

if /i "%1"=="up"       goto :mode
if /i "%1"=="switch"   goto :mode
if /i "%1"=="down"     ( %MS% down & goto :eof )
if /i "%1"=="status"   ( %MS% status --api-key-file "%BACKEND_KEY%" & goto :eof )
if /i "%1"=="gateway"  ( "%PY%" "%KIT%\scripts\gateway\gateway.py" --config "%GATEWAY%" & goto :eof )
if /i "%1"=="stop-all" goto :stopall
echo usage: qwen4 up^|switch MODE ^| down ^| status ^| gateway ^| stop-all
goto :eof

:mode
set F=
if /i "%2"=="dual-fast"      set F=%MODES%\dual-gpu-independent-gsq.json
if /i "%2"=="single-fast"    set F=%MODES%\dual-gpu-balanced.json
if /i "%2"=="single-long"    set F=%MODES%\dual-gpu-max-context.json
if /i "%2"=="single-quality" set F=%MODES%\dual-gpu-max-intelligence.json
if /i "%2"=="one-gpu"        set F=%MODES%\single-gpu-fast.json
if "%F%"=="" ( echo unknown mode "%2" & exit /b 2 )
%MS% %1 "%F%" --api-key-file "%BACKEND_KEY%"
goto :eof

:stopall
rem Order matters: the engines first (release verified), then the supervisor task, then the gateway.
%MS% down
schtasks /End /TN Qwen4-Mode >nul 2>&1
schtasks /End /TN Qwen4-Gateway >nul 2>&1
%MS% status
goto :eof
