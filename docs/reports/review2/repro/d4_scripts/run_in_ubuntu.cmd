@echo off
rem Usage: run_in_ubuntu.cmd <script.sh under D:\FA26AI71_d4\scripts>  — runs it in Ubuntu-E, window stays open.
wsl -d Ubuntu-E -- bash -c "tr -d '\r' < /mnt/d/FA26AI71_d4/scripts/%1 > /tmp/%1 && bash /tmp/%1; echo; echo '== job finished, window kept open'; exec bash"
