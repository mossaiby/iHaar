# Collocation versus Q2 finite elements on identical grids (a): relative H1 error versus unknowns.
# Run from paper/Figures:  gnuplot -e "fmt='pdf'" Q2-Error.plt   (EPS without the -e option)
# Included at width=0.485\textwidth (2.5in in sn-jnl), so the 8 pt font prints at 8 pt.
if (!exists("fmt")) fmt = "eps"
eval sprintf("set terminal %scairo enhanced color font 'STIX Two Text,8' fontscale 0.75 size 2.5in,1.95in", fmt)
set output "Q2-Error." . fmt
load "common.gp"

#set grid
set logscale x
set logscale y
set format x "10^{/*0.7 %L}"
set format y "10^{/*0.7 %L}"

set xlabel "unknowns"
set ylabel "relative {/:Italic H}^1 error"
set xr [1e2:1e7]
set yr [1e-6:1]
set key bottom left

plot "data/q2_error.csv" using 5:6 title "HWCM, adapted grids"   w lp ls 1, \
     ""                  using 7:8 title "{/:Italic Q}_2, same grids"   w lp ls 2, \
     ""                  using 1:2 title "HWCM, uniform"         w lp ls 1 dt (2,2) pt 6, \
     ""                  using 3:4 title "{/:Italic Q}_2, uniform"      w lp ls 2 dt (2,2) pt 4
