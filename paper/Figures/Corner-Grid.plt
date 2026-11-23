# Corner example (b): grid after 12 refinement cycles; red edge = traction-free face, star = singular point.
# Run from paper/Figures:  gnuplot -e "fmt='pdf'" Corner-Grid.plt   (EPS without the -e option)
# Included at width=0.485\textwidth (2.5in in sn-jnl), so the 8 pt font prints at 8 pt.
if (!exists("fmt")) fmt = "eps"
eval sprintf("set terminal %scairo enhanced color font 'STIX Two Text,8' fontscale 0.75 size 2.5in,1.95in", fmt)
set output "Corner-Grid." . fmt
load "common.gp"
set lmargin 0
set rmargin 0

#set grid
#set logscale x
#set logscale y

set size ratio -1
set xlabel "{/:Italic x}"
set ylabel "{/:Italic y}"
set xr [0:1]
set yr [0:1]
set xtics 0.5
set ytics 0.5
unset key

# traction-free face y = 1 (red) and the singular point (0, 1)
set arrow 1 from 0,1 to 1,1 nohead lc "red" lw 3 front
set object 1 circle at 0,1 size 0.018 fc "red" fs solid border lc "black" lw 0.5 front noclip

plot "data/trac_grid.csv" using 1:(0):(0):(1) w vectors nohead lc "gray30" lw 0.4, \
     ""                   using (0):2:(1):(0) w vectors nohead lc "gray30" lw 0.4
