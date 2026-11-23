# Thin-interface Cahn-Hilliard run: nodal values along a grid line crossing an interface, with the tanh profile.
# Run from paper/Figures:  gnuplot -e "fmt='pdf'" CH-Profile.plt   (EPS without the -e option)
# Included at width=0.485\textwidth (2.5in in sn-jnl), so the 8 pt font prints at 8 pt.
if (!exists("fmt")) fmt = "eps"
eval sprintf("set terminal %scairo enhanced color font 'STIX Two Text,8' fontscale 0.75 size 2.5in,1.95in", fmt)
set output "CH-Profile." . fmt
load "common.gp"

#set grid
#set logscale x
#set logscale y

set xlabel "{/:Italic x}"
set ylabel "{/:Italic u_h}"
set xr [0.505:0.535]
set yr [-1.5:1.5]
set xtics 0.01
set format x "%.2f"
set ytics 1
set xzeroaxis lt 1 lc "gray70" lw 0.5
set key bottom right

plot "data/ch_profile.csv" using 3:4 title "tanh profile" w l ls 3, \
     ""                    using 1:2 title "nodal values"                       w p ls 1
