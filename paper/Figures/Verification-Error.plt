# Verification figure (a): maximum nodal error versus cells per direction for the two model problems.
# Run from paper/Figures:  gnuplot -e "fmt='pdf'" Verification-Error.plt   (EPS without the -e option)
# Included at width=0.485\textwidth (2.5in in sn-jnl), so the 8 pt font prints at 8 pt.
if (!exists("fmt")) fmt = "eps"
eval sprintf("set terminal %scairo enhanced color font 'STIX Two Text,8' fontscale 0.75 size 2.5in,1.95in", fmt)
set output "Verification-Error." . fmt
load "common.gp"

#set grid
set logscale x 2
set logscale y
#set format x "10^{/*0.7 %L}"
set format y "10^{/*0.7 %L}"

set xlabel "cells per direction {/:Italic N}"
set ylabel "maximum nodal error"
set xtics (4, 16, 64, 256, 1024)
set key bottom left

# reference slopes anchored at the first data points (stats before the ranges are set)
stats "data/verification.csv" every ::0::0 using 1 nooutput
N0 = STATS_min
stats "data/verification.csv" every ::0::0 using 2 nooutput
e2 = 0.5 * STATS_min
stats "data/verification.csv" every ::0::0 using 6 nooutput
e4 = 0.3 * STATS_min
in(x) = (x >= 8 && x <= 512) ? 1 : NaN
set samples 100
set xr [4:1024]
set yr [1e-12:1]

plot "data/verification.csv" using 1:2 title "−Δ{/:Italic u} = {/:Italic f}, uniform" w lp ls 1, \
     ""                      using 1:3 title "−Δ{/:Italic u} = {/:Italic f}, graded"  w lp ls 2, \
     ""                      using 4:5 title "{/:Italic u} − Δ{/:Italic u} = {/:Italic f}, {/:Bold D}_2" w lp ls 4, \
     ""                      using 4:6 title "{/:Italic u} − Δ{/:Italic u} = {/:Italic f}, {/:Bold D}_2^{(4)}" w lp ls 5, \
     in(x) * e2 * (x / N0)**-2 title "slope −2" w l ls 3, \
     in(x) * e4 * (x / N0)**-4 title "slope −4" w l ls 3 lc "gray50"
