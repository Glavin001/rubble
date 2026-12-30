#!/bin/sh
# tile_outlines.sh CRASH VIEW "m1 m2 ..." OUT, run in a folder holding twin-CRASH/ and ref-CRASH/
# (crash_outlines renders): the twin row above the reference row, one column per moment.
# CROP=crop=w:h:x:y crops each frame first (ffmpeg filter); local pictures only, never committed.
c=$1; v=$2; ms=$3; out=$4; args=""; f=""; n=0
for who in twin ref; do for m in $ms; do args="$args -i \"$who-$c/$m-$v.png\""; done; done
k=$(echo $ms | wc -w | tr -d ' ')
i=0; for who in twin ref; do row=""; for m in $ms; do f="$f[$i:v]${CROP:-null},scale=640:-2,drawtext=text='$who $m':x=10:y=10:fontsize=22:fontcolor=black[p$i];"; row="$row[p$i]"; i=$((i+1)); done; f="$f${row}hstack=inputs=$k[r$who];"; done
f="$f[rtwin][rref]vstack=inputs=2"
eval ffmpeg -loglevel error -y $args -filter_complex "\"$f\"" -frames:v 1 "\"$out\""
