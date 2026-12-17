@echo off
setlocal
cd /d "%~dp0"
title AgentFW Dashboard
python -m agentfw serve --projects --port 0
if errorlevel 1 pause
