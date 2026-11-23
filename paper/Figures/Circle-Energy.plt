# Allen-Cahn shrinking circle (b): discrete energy versus time.
# Run from paper/Figures:  gnuplot -e "fmt='pdf'" Circle-Energy.plt   (EPS without the -e option)
# Included at width=0.485\textwidth (2.5in in sn-jnl), so the 8 pt font prints at 8 pt.
if (!exists("fmt")) fmt = "eps"
eval sprintf("set terminal %scairo enhanced color font 'STIX Two Text,8' fontscale 0.75 size 2.5in,1.95in", fmt)
set output "Circle-Energy." . fmt
load "common.gp"

#set grid
#set logscale x
#set logscale y

set xlabel "{/:Italic t}"
set ylabel "discrete free energy"
set xr [0:40]
set yr [0.028:0.037]
set xtics 10
set ytics 0.002
set format y "%.3f"
set key top right

plot "data/ac_circle.csv" using 1:3   title "64^2, {/:Bold D}_2"        w l ls 2, \
     ""                   using 4:6   title "64^2, {/:Bold D}_2^{(4)}"  w l ls 4, \
     ""                   using 7:9   title "128^2, {/:Bold D}_2^{(4)}" w l ls 5, \
     ""                   using 10:12 title "256^2, {/:Bold D}_2^{(4)}" w l ls 1
