# Seeded phase separation (Cahn-Hilliard, epsilon = 0.001): free energy versus time on two grids.
# Run from paper/Figures:  gnuplot -e "fmt='pdf'" Seed-Energy.plt   (EPS without the -e option)
# Included at width=0.485\textwidth (2.5in in sn-jnl), so the 8 pt font prints at 8 pt.
if (!exists("fmt")) fmt = "eps"
eval sprintf("set terminal %scairo enhanced color font 'STIX Two Text,8' fontscale 0.75 size 2.5in,1.95in", fmt)
set output "Seed-Energy." . fmt
load "common.gp"

#set grid
set logscale x
set format x "10^{/*0.7 %L}"
set format y "%.2f"

set xlabel "{/:Italic t}"
set ylabel "free energy"
set xr [1e-6:1]
set yr [0:0.3]
set xtics 1e-6, 1e1
set ytics 0.05
set mxtics 1
set key top right

plot "data/pf_seed.csv" using 1:2 title "100^2"  w l ls 2, \
     ""                 using 3:4 title "2048^2" w l ls 1
