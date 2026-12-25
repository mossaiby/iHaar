# Drop formation: GMRES iterations per trial step versus scaled time.
# Run from paper/Figures:  gnuplot -e "fmt='pdf'" Drops-Gmres.plt   (EPS without the -e option)
# Included at width=0.485\textwidth (2.5in in sn-jnl), so the 8 pt font prints at 8 pt.
if (!exists("fmt")) fmt = "eps"
eval sprintf("set terminal %scairo enhanced color font 'STIX Two Text,8' fontscale 0.75 size 2.5in,1.95in", fmt)
set output "Drops-Gmres." . fmt
load "common.gp"

#set grid
set logscale x
set format x "10^{/*0.7 %L}"

set xlabel "scaled time {/:Italic t}/{/:Italic ε}^2"
set ylabel "GMRES iterations per step"
set xr [10:1e8]
set yr [0:250]
set xtics 1e1, 1e2
set ytics 50
set mxtics 1
set key top left

plot "data/pf_steps.csv" using 1:3 title "{/:Italic ε} = 0.0183, 256^2" w l ls 2, \
     ""                  using 4:6 title "{/:Italic ε} = 0.01, 512^2"   w l ls 4, \
     ""                  using 7:9 title "{/:Italic ε} = 0.001, 4096^2" w l ls 1
