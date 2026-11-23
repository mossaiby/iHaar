# Corner example (c): cell size versus distance to the singular point on the grid after 12 cycles.
# Run from paper/Figures:  gnuplot -e "fmt='pdf'" Corner-CellSize.plt   (EPS without the -e option)
# Included at width=0.485\textwidth (2.5in in sn-jnl), so the 8 pt font prints at 8 pt.
if (!exists("fmt")) fmt = "eps"
eval sprintf("set terminal %scairo enhanced color font 'STIX Two Text,8' fontscale 0.75 size 2.5in,1.95in", fmt)
set output "Corner-CellSize." . fmt
load "common.gp"

#set grid
set logscale x
set logscale y
set format x "10^{/*0.7 %L}"
set format y "10^{/*0.7 %L}"

set xlabel "distance to the singular point"
set ylabel "cell size {/:Italic h}"
set xr [1e-5:1]
set yr [1e-5:1]
set key top left

plot "data/trac_cellsize.csv" using 1:2 title "{/:Italic x}-direction" w p ls 1, \
     ""                       using 3:4 title "{/:Italic y}-direction" w p ls 2 pt 4
