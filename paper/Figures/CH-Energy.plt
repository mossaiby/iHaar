# Thin-interface Cahn-Hilliard run: discrete energy versus time.
# Run from paper/Figures:  gnuplot -e "fmt='pdf'" CH-Energy.plt   (EPS without the -e option)
# Included at width=0.485\textwidth (2.5in in sn-jnl), so the 8 pt font prints at 8 pt.
if (!exists("fmt")) fmt = "eps"
eval sprintf("set terminal %scairo enhanced color font 'STIX Two Text,8' fontscale 0.75 size 2.5in,1.95in", fmt)
set output "CH-Energy." . fmt
load "common.gp"

#set grid
set logscale x
set logscale y
set format x "10^{/*0.7 %L}"
#set format y "10^{/*0.7 %L}"

set xlabel "{/:Italic t}"
set ylabel "discrete free energy"
set xr [1e-5:0.1]
set yr [0.02:0.3]
set ytics ("0.02" 0.02, "0.05" 0.05, "0.1" 0.1, "0.2" 0.2)
unset key

plot "data/ch_energy.csv" using 1:2 w l ls 1
