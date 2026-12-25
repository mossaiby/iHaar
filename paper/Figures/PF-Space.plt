# Smooth phase-field solutions: error at the final time versus cells per direction (reference N = 486).
# Run from paper/Figures:  gnuplot -e "fmt='pdf'" PF-Space.plt   (EPS without the -e option)
# Included at width=0.485\textwidth (2.5in in sn-jnl), so the 8 pt font prints at 8 pt.
if (!exists("fmt")) fmt = "eps"
eval sprintf("set terminal %scairo enhanced color font 'STIX Two Text,8' fontscale 0.75 size 2.5in,1.95in", fmt)
set output "PF-Space." . fmt
load "common.gp"

#set grid
set logscale x 3
set logscale y
set format y "10^{/*0.7 %L}"

set xlabel "cells per direction {/:Italic N}"
set ylabel "maximum nodal error"
set xr [14:210]
set yr [1e-12:1e-1]
set xtics (18, 54, 162)
set ytics 1e-12, 1e2
set key bottom left

plot "data/pf_space.csv" using 1:5 title "Allen–Cahn, {/:Bold D}_2"                     w lp ls 1 pt 6 dt 2, \
     ""                  using 1:6 title "Cahn–Hilliard, {/:Bold D}_2"                  w lp ls 2 pt 4, \
     ""                  using 1:2 title "Allen–Cahn, {/:Bold D}_2^{(4)}"               w lp ls 1, \
     ""                  using 1:3 title "Cahn–Hilliard, {/:Bold D}_2^{(4)}"            w lp ls 5, \
     ""                  using 1:4 title "degenerate Cahn–Hilliard, {/:Bold D}_2^{(4)}" w lp ls 4, \
     1.2e-2 * (x / 18.0)**-2 title "slopes −2 and −4" w l ls 3, \
     4.0e-5 * (x / 18.0)**-4 notitle w l ls 3
