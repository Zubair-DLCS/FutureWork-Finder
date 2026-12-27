@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    py -3.12 -m venv .venv || py -3.13 -m venv .venv || goto failed
)
set "PY=.venv\Scripts\python.exe"
"%PY%" -m pip install -q -r requirements.txt || goto failed
if not exist fws.csv (
    curl.exe --fail --location --retry 4 "https://raw.githubusercontent.com/xiangyi-njust/FWS/main/Dataset/Corpus_For_FWS_Recognition.csv" -o fws.csv.part || goto failed
    move /-Y fws.csv.part fws.csv || goto failed
)
if /I "%~1"=="prepare" goto prepare
echo 1. Prepare separate A and B review sheets
echo 2. Compare completed sheets and create an adjudication sheet
echo 3. Verify adjudication and freeze reviewed labels
choice /C 123 /M "Select the stage"
if errorlevel 4 goto failed
if errorlevel 3 goto finish
if errorlevel 2 goto compare
:prepare
"%PY%" -m benchmarks.blind_review prepare || goto failed
goto done
:compare
"%PY%" -m benchmarks.blind_review compare || goto failed
goto done
:finish
"%PY%" -m benchmarks.blind_review finish || goto failed
:done
echo Completed. See private-review and benchmarks\HUMAN_REVIEW.md.
if "%~1"=="" pause
exit /b 0
:failed
echo Stage failed. Read the error above before retrying.
if "%~1"=="" pause
exit /b 1
