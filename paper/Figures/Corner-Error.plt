# Corner example (a): relative H1 error versus unknowns, uniform and adaptive grids, scaled indicator.
# Run from paper/Figures:  gnuplot -e "fmt='pdf'" Corner-Error.plt   (EPS without the -e option)
# Included at width=0.485\textwidth (2.5in in sn-jnl), so the 8 pt font prints at 8 pt.
if (!exists("fmt")) fmt = "eps"
eval sprintf("set terminal %scairo enhanced color font 'STIX Two Text,8' fontscale 0.75 size 2.5in,1.95in", fmt)
set output "Corner-Error." . fmt
load "common.gp"

#set grid
set logscale x
set logscale y
set format x "10^{/*0.7 %L}"
set format y "10^{/*0.7 %L}"

set xlabel "unknowns"
set ylabel "relative {/:Italic H}^1 error"
set key bottom left

# reference rates: lambda/2 = 0.2722 for the uniform grids (nu = 0.3), 1 for the adaptive grids
# (stats before the ranges are set)
stats "data/trac_error.csv" every ::1::1 using 1 nooutput
d1 = STATS_min
stats "data/trac_error.csv" every ::1::1 using 2 nooutput
e1 = 1.5 * STATS_min
stats "data/trac_error.csv" using 3 nooutput
dn = STATS_max
stats "data/trac_error.csv" using 4 nooutput
en = 0.6 * STATS_min
in(x) = (x >= 300 && x <= 1.5e5) ? 1 : NaN
set samples 100
set xr [1e2:1e6]
set yr [1e-6:1]

plot "data/trac_error.csv" using 1:2 title "uniform"            w lp ls 2, \
     ""                    using 3:4 title "adaptive"           w lp ls 1, \
     ""                    using 3:5 title "indicator (scaled)" w l ls 4 dt (2,2), \
     in(x) * e1 * (x / d1)**-0.2722 title "{/:Italic n}^{−{/:Italic λ}/2}" w l ls 3, \
     in(x) * en * (x / dn)**-1      title "{/:Italic n}^{−1}" w l ls 3 lc "gray50"
