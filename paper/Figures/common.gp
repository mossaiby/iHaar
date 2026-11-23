# Shared settings of the panel scripts, loaded right after the terminal line.
# Data: data/*.csv, written by experiments/export_plot_data.py.
set encoding utf8
set minussign                  # true minus sign in tic labels; write "−" (U+2212) in labels
set datafile separator ","
set datafile missing "NaN"

# Fixed margins (character units), so panels placed side by side have the same axes box
# Note: cairo drops a whole label that contains "√" in STIX Two Text, so avoid that character.
set lmargin 8.5
set rmargin 1.8
set tmargin 0.8
set bmargin 3.0
set border lw 0.8
set tics scale 0.6
set mxtics default
set key font ",7" spacing 1.0 samplen 2.5 Left reverse

# Line conventions: reference black dash-dot, proposed method red solid, second variant blue
# dashed, further curves web-green, dark-violet, gray
set style line 1 lt 1 lc "red"         lw 1.5 dt 1         pt 7  ps 0.45
set style line 2 lt 1 lc "blue"        lw 1.5 dt (5,3)     pt 5  ps 0.40
set style line 3 lt 1 lc "black"       lw 1.2 dt (8,3,2,3) pt 6  ps 0.50
set style line 4 lt 1 lc "web-green"   lw 1.5 dt 1         pt 9  ps 0.55
set style line 5 lt 1 lc "dark-violet" lw 1.5 dt 1         pt 11 ps 0.55
set style line 6 lt 1 lc "gray40"      lw 1.5 dt 1         pt 13 ps 0.55
