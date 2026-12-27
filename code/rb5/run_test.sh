#!/bin/bash
# Run the pipeline on the board and stop it if any sensor passes the heat limit.
#   run_test.sh <name> <seconds> <period_ms> <height_m or telemetry.csv> [limit in 1/1000 deg C] [high|balanced|saver]
# Expects in this folder: monooa_rb5, settings.txt, midas.dlc, yolox_tiny.dlc, frames.bgr, frames.size
# (width height), and the SNPE libraries in lib/ and dsp/. Writes results_<name>/.
set -u
cd "$(dirname "$0")" || exit 1
[ $# -ge 4 ] || { sed -n 2,6p "$0"; exit 2; }
export LD_LIBRARY_PATH=$PWD/lib
export ADSP_LIBRARY_PATH="$PWD/dsp;/usr/lib/rfsa/adsp;/dsp/cdsp;/dsp"
gpu=/sys/class/kgsl/kgsl-3d0; limit=${5:-85000}; out=results_$1
read -r w h < frames.size
mkdir "$out" || exit 1
./monooa_rb5 settings.txt midas.dlc yolox_tiny.dlc frames.bgr "$w" "$h" "$4" "$3" "$2" "$out/frames.csv" "${6:-balanced}" \
  > "$out/log.txt" 2>&1 & pid=$!
echo "t,gpu_busy,gpu_mhz,max_temp,rss_kb,gpu_kb,avail_kb,cpu_total,cpu_idle" > "$out/samples.csv"
while kill -0 $pid 2>/dev/null; do
  temp=$(cat /sys/class/thermal/thermal_zone*/temp 2>/dev/null | awk '$1<150000&&$1>m{m=$1}END{print m+0}')
  rss=$(awk '/VmRSS/{print $2}' /proc/$pid/status 2>/dev/null)
  mem=$(cat /sys/class/kgsl/kgsl/proc/$pid/kernel 2>/dev/null | awk '{s+=$1}END{print int(s/1024)}')
  read -r _ a b c d e f g i _ < /proc/stat
  echo "$(date +%s),$(tr -d ' %' < $gpu/gpu_busy_percentage),$(($(cat $gpu/gpuclk)/1000000)),$temp,${rss:-0},${mem:-0},$(awk '/MemAvailable/{print $2}' /proc/meminfo),$((a+b+c+d+e+f+g+i)),$((d+e))" >> "$out/samples.csv"
  if [ "$temp" -gt "$limit" ] || [ "$temp" -eq 0 ]; then    # 0 = no sensor readable: do not run blind
    echo "HEAT STOP at $temp" | tee "$out/HEAT"; kill $pid
  fi
  sleep 1
done
wait $pid; echo "exit code $?" >> "$out/log.txt"; cat "$out/log.txt"
