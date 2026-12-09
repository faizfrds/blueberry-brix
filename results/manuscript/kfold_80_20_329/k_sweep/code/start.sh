#!/bin/bash
# (re)start: drop claims of unfinished tasks, launch 2 workers x 2 threads
R=/home/user/kcv/runs; mkdir -p $R/claims; rm -rf $R/claims/*
for w in $(seq 1 ${NW:-2}); do NT=${NT:-2} nohup bash /home/user/kcv/scripts/worker.sh $w > /dev/null 2>&1 & sleep 20; done
