#let routeplot = {
  let blue=rgb("#006D68")
  let red=rgb("#AC4821")
  let muted=rgb("#42596A")
  set text(font:("Arial","Hiragino Sans GB"),size:9pt,fill:muted)
  box(width:222pt,height:139pt)[
    #place(top+left,dx:87pt,dy:45pt,rect(width:48pt,height:48pt,fill:rgb("#DDE6EA"),stroke:.6pt+muted))
    #place(top+left,dx:102pt,dy:64pt,[障碍])
    #place(top+left,line(start:(15pt,69pt),end:(63pt,13.8pt),stroke:1.7pt+blue))
    #place(top+left,line(start:(63pt,13.8pt),end:(159pt,13.8pt),stroke:1.7pt+blue))
    #place(top+left,line(start:(159pt,13.8pt),end:(207pt,69pt),stroke:1.7pt+blue))
    #place(top+left,line(start:(15pt,69pt),end:(63pt,109.8pt),stroke:1.7pt+red))
    #place(top+left,line(start:(63pt,109.8pt),end:(159pt,109.8pt),stroke:1.7pt+red))
    #place(top+left,line(start:(159pt,109.8pt),end:(207pt,69pt),stroke:1.7pt+red))
    #for (x,y,c) in ((15pt,69pt,muted),(207pt,69pt,muted),(63pt,13.8pt,blue),(159pt,13.8pt,blue),(111pt,13.8pt,blue),(63pt,109.8pt,red),(159pt,109.8pt,red)){
      place(top+left,dx:x - 3pt,dy:y - 3pt,circle(radius:3pt,stroke:.6pt+white,fill:c))
    }
    #place(top+left,dx:2pt,dy:65pt,[S])
    #place(top+left,dx:214pt,dy:65pt,[G])
    #place(top+left,dx:75pt,dy:24pt,text(fill:blue)[超预算 · 三个航点])
    #place(top+left,dx:75pt,dy:119pt,text(fill:red)[预算内 · 两个航点])
  ]
}
