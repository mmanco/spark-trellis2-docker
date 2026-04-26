@echo off
rem Usage:
rem   build.bat
rem       Build the local Docker image as "trellis2".
rem
rem   set IMAGE=trellis2-spark
rem   build.bat
rem       Build with a custom image name.
rem
rem Extra Docker build flags can be passed through:
rem   build.bat --no-cache
rem
setlocal

set "SCRIPT_DIR=%~dp0"
if "%IMAGE%"=="" set "IMAGE=trellis2"
if "%DOCKERFILE%"=="" set "DOCKERFILE=%SCRIPT_DIR%Dockerfile"

docker build -f "%DOCKERFILE%" -t "%IMAGE%" %* "%SCRIPT_DIR%"
exit /b %ERRORLEVEL%
