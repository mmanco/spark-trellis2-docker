@echo off
rem Usage:
rem   launch.bat
rem       Start a shell inside the "trellis2" container.
rem
rem   set IMAGE=trellis2-spark
rem   launch.bat
rem       Start a shell using a custom image name.
rem
rem   launch.bat python app.py
rem       Start the TRELLIS.2 Gradio web interface directly.
rem
rem After launching a plain shell, run this inside the container to start Gradio:
rem   python app.py
rem
rem Then open:
rem   http://localhost:7860
rem
setlocal

if "%IMAGE%"=="" set "IMAGE=trellis2"
set CONTAINER=trellis2
set HF_CACHE=%USERPROFILE%\.cache\huggingface

if not exist "%HF_CACHE%" mkdir "%HF_CACHE%"

docker image inspect %IMAGE% >nul 2>&1
if errorlevel 1 (
    echo Building %IMAGE% image...
    docker build -t %IMAGE% "%~dp0" || exit /b 1
)

docker run --rm -it ^
    --gpus all ^
    --name %CONTAINER% ^
    --shm-size=16g ^
    -e HF_TOKEN=%HF_TOKEN% ^
    -e GRADIO_SERVER_NAME=0.0.0.0 ^
    -e GRADIO_SERVER_PORT=7860 ^
    -v "%~dp0:/workspace/host" ^
    -v "%HF_CACHE%:/root/.cache/huggingface" ^
    -p 7860:7860 ^
    %IMAGE% %*

endlocal
