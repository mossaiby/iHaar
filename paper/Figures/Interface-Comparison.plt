# Planar interface: maximum nodal error versus nodes per interface width sqrt(2) epsilon for five operators.
# Run from paper/Figures:  gnuplot -e "fmt='pdf'" Interface-Comparison.plt   (EPS without the -e option)
# Included at width=0.485\textwidth (2.5in in sn-jnl), so the 8 pt font prints at 8 pt.
if (!exists("fmt")) fmt = "eps"
eval sprintf("set terminal %scairo enhanced color font 'STIX Two Text,8' fontscale 0.75 size 2.5in,1.95in", fmt)
set output "Interface-Comparison." . fmt
load "common.gp"

#set grid
set logscale x 2
set logscale y
#set format x "10^{/*0.7 %L}"
set format y "10^{/*0.7 %L}"

set xlabel "nodes per interface width"
set ylabel "maximum nodal error"
set xr [0.25:16]
set yr [1e-16:10]
set xtics ("0.5" 0.5, "1" 1, "2" 2, "4" 4, "8" 8)
set ytics 1e-15, 1e5
set key bottom left

plot "data/scheme_comparison.csv" using 1:4 title "HWCM, {/:Bold D}_2^{(4)}" w lp ls 1, \
     ""                           using 1:3 title "HWCM, {/:Bold D}_2"       w lp ls 2, \
     ""                           using 1:2 title "3-point differences"             w lp ls 3 pt 8, \
     ""                           using 1:5 title "compact (Padé)"                  w lp ls 4, \
     ""                           using 1:6 title "cosine pseudo-spectral"          w lp ls 5
