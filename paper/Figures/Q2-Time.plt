# Collocation versus Q2 finite elements on identical grids (b): solve time versus error (converged solves only).
# Run from paper/Figures:  gnuplot -e "fmt='pdf'" Q2-Time.plt   (EPS without the -e option)
# Included at width=0.485\textwidth (2.5in in sn-jnl), so the 8 pt font prints at 8 pt.
if (!exists("fmt")) fmt = "eps"
eval sprintf("set terminal %scairo enhanced color font 'STIX Two Text,8' fontscale 0.75 size 2.5in,1.95in", fmt)
set output "Q2-Time." . fmt
load "common.gp"

#set grid
set logscale x
set logscale y
set format x "10^{/*0.7 %L}"
set format y "10^{/*0.7 %L}"

set xlabel "relative {/:Italic H}^1 error"
set ylabel "solve time [s]"
set xr [1:1e-5]
set xtics (1, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5)
set mxtics 10
set yr [1e-3:1e9]
set ytics 1e-3,100,1e9
set key top left

plot "data/q2_time.csv" using 1:2 title "HWCM, GMRES + FDM" w lp ls 1, \
     ""                 using 3:4 title "{/:Italic Q}_2, CG + fast diag."   w lp ls 2, \
     ""                 using 3:5 title "{/:Italic Q}_2, sparse direct"     w lp ls 4, \
     ""                 using 6:7 title "{/:Italic Q}_2, CG + AMG (default)"   w lp ls 5, \
     ""                 using 8:9 title "{/:Italic Q}_2, CG + AMG (evolution)" w lp ls 6
