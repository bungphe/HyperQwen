@echo off
chcp 65001 >nul
:: Check for admin rights and auto-elevate
net session >nul 2>&1
if %errorlevel% neq 0 (
    echo Đang yêu cầu quyền Administrator...
    powershell -Command "Start-Process '%~f0' -Verb RunAs"
    exit /b
)

echo Đang mở port 18020 trên Windows Firewall (Inbound TCP)...
netsh advfirewall firewall delete rule name="Qwen3.8-27B-18020" >nul 2>&1
netsh advfirewall firewall add rule name="Qwen3.8-27B-18020" dir=in action=allow protocol=TCP localport=18020 profile=any description="Mo port 18020 cho Qwen3.8-27B LAN"

if %errorlevel% equ 0 (
    echo.
    echo ==============================================================
    echo [THÀNH CÔNG] Đã mở port 18020 trên Windows Firewall!
    echo Các thiết bị trong mạng LAN có thể kết nối tới:
    echo   http://192.168.1.3:18020/v1
    echo ==============================================================
) else (
    echo.
    echo [THẤT BẠI] Không thể thêm rule vào Windows Firewall.
)
pause
