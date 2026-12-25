# Smooth phase-field solutions: error at the final time versus number of uniform time steps.
# Run from paper/Figures:  gnuplot -e "fmt='pdf'" PF-Time.plt   (EPS without the -e option)
# Included at width=0.485\textwidth (2.5in in sn-jnl), so the 8 pt font prints at 8 pt.
if (!exists("fmt")) fmt = "eps"
eval sprintf("set terminal %scairo enhanced color font 'STIX Two Text,8' fontscale 0.75 size 2.5in,1.95in", fmt)
set output "PF-Time." . fmt
load "common.gp"

#set grid
set logscale x 2
set logscale y
set format y "10^{/*0.7 %L}"

set xlabel "number of time steps"
set ylabel "maximum nodal error"
set xr [14:900]
set yr [1e-8:1e-1]
set xtics (20, 40, 80, 160, 320, 640)
set key top right

plot "data/pf_time.csv" using 1:2 title "Allen–Cahn"                w lp ls 1, \
     ""                 using 1:3 title "Cahn–Hilliard"             w lp ls 2, \
     ""                 using 1:4 title "degenerate Cahn–Hilliard"  w lp ls 4, \
     2.2e-3 * (x / 20.0)**-2 title "slope −2" w l ls 3
