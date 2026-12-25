# Shape anisotropy a4 of the final state versus nodes per epsilon.
# Run from paper/Figures:  gnuplot -e "fmt='pdf'" Drops-Anisotropy.plt   (EPS without the -e option)
# Included at width=0.485\textwidth (2.5in in sn-jnl), so the 8 pt font prints at 8 pt.
if (!exists("fmt")) fmt = "eps"
eval sprintf("set terminal %scairo enhanced color font 'STIX Two Text,8' fontscale 0.75 size 2.5in,1.95in", fmt)
set output "Drops-Anisotropy." . fmt
load "common.gp"

#set grid
set xlabel "{/:Italic ε}/{/:Italic h}"
set ylabel "{/:Italic a}_4"
set xr [0:6]
set yr [0:1]
set format y "%.1f"
set ytics 0.2
set key top right

plot "data/pf_anisotropy.csv" using 1:2 title "{/:Italic ε} = 0.0183" w lp ls 2, \
     ""                       using 1:3 title "{/:Italic ε} = 0.01"   w lp ls 4, \
     ""                       using 1:4 title "{/:Italic ε} = 0.001"  w p  ls 1 ps 0.8
