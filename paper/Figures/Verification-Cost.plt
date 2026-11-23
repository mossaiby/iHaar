# Verification figure (b): wall time of one solve versus number of unknowns for four solvers.
# Run from paper/Figures:  gnuplot -e "fmt='pdf'" Verification-Cost.plt   (EPS without the -e option)
# Included at width=0.485\textwidth (2.5in in sn-jnl), so the 8 pt font prints at 8 pt.
if (!exists("fmt")) fmt = "eps"
eval sprintf("set terminal %scairo enhanced color font 'STIX Two Text,8' fontscale 0.75 size 2.5in,1.95in", fmt)
set output "Verification-Cost." . fmt
load "common.gp"

#set grid
set logscale x
set logscale y
set format x "10^{/*0.7 %L}"
set format y "10^{/*0.7 %L}"

set xlabel "unknowns"
set ylabel "time [s]"
set xr [1e2:1e7]
set yr [1e-6:1e3]
set key top left

plot "data/cost.csv" using 1:2 title "dense system"             w lp ls 3, \
     ""              using 1:3 title "Bartels–Stewart"          w lp ls 4, \
     ""              using 1:4 title "fast diag. (setup + solve)" w lp ls 1, \
     ""              using 1:5 title "fast diag. (solve only)"  w lp ls 2, \
     ""              using 1:6 title "cosine transform"         w lp ls 5
