# Planar interface (epsilon = 0.01): maximum nodal error versus cells across the interface direction.
# Run from paper/Figures:  gnuplot -e "fmt='pdf'" Interface-Comparison.plt   (EPS without the -e option)
# Included at width=0.485\textwidth (2.5in in sn-jnl), so the 8 pt font prints at 8 pt.
if (!exists("fmt")) fmt = "eps"
eval sprintf("set terminal %scairo enhanced color font 'STIX Two Text,8' fontscale 0.75 size 2.5in,1.95in", fmt)
set output "Interface-Comparison." . fmt
load "common.gp"

#set grid
set logscale x 2
set logscale y
set format y "10^{/*0.7 %L}"

set xlabel "cells {/:Italic N}"
set ylabel "maximum nodal error"
set xr [13:480]
set yr [1e-16:10]
set xtics (16, 32, 64, 128, 256)
set ytics 1e-15, 1e5
set key bottom left

plot "data/pf_interface.csv" using 1:4 title "{/:Bold D}_2^{(4)}"         w lp ls 1, \
     ""                      using 1:3 title "{/:Bold D}_2"               w lp ls 2, \
     ""                      using 7:8 title "{/:Bold D}_2, graded grid"  w lp ls 6, \
     ""                      using 1:2 title "three-point differences"    w lp ls 3 pt 8, \
     ""                      using 1:5 title "compact (Padé)"             w lp ls 4, \
     ""                      using 1:6 title "cosine pseudo-spectral"     w lp ls 5
