package local.jjadvisor;

import android.content.res.AssetManager;
import android.media.Image;
import java.io.*;
import java.util.*;
import org.opencv.core.*;
import org.opencv.dnn.*;
import org.opencv.imgproc.Imgproc;

final class Reader {
    private final Net net;
    private final ReplayLayout replay=new ReplayLayout();
    private String previous = "";

    int intervalMillis() {
        return previous.startsWith("R/") ? 250 : 550;
    }

    Reader(AssetManager assets) throws IOException {
        System.loadLibrary("opencv_java4");
        Core.setNumThreads(2);
        MatOfByte cfg=asset(assets,"cards.cfg"), weights=asset(assets,"cards-v6.weights");
        try {
            net=Dnn.readNetFromDarknet(cfg,weights);
        } finally {
            cfg.release();
            weights.release();
        }
    }

    private static MatOfByte asset(AssetManager assets, String name) throws IOException {
        try (InputStream in=assets.open(name); ByteArrayOutputStream data=new ByteArrayOutputStream()) {
            byte[] buf=new byte[32768];
            int n;
            while ((n=in.read(buf))!=-1) data.write(buf,0,n);
            return new MatOfByte(data.toByteArray());
        }
    }

    String read(Image image) {
        Image.Plane p=image.getPlanes()[0];
        int w=image.getWidth(), h=image.getHeight();
        if (w<=h || p.getPixelStride()!=4) {
            previous="";
            return "请横屏显示牌桌";
        }
        Mat rgba=new Mat(h,w,CvType.CV_8UC4,p.getBuffer(),p.getRowStride());
        Mat scaled=new Mat(), rgb=new Mat(), table=null;
        try {
            table=content(rgba);
            if (table.cols()>=2*table.rows()) {
                Imgproc.resize(table,scaled,new Size(ReplayLayout.WIDTH,ReplayLayout.HEIGHT));
                Imgproc.cvtColor(scaled,rgb,Imgproc.COLOR_RGBA2RGB);
                rgb.get(0,0,replay.buffer());
                if (replay.ready()) return analyzeReplay(rgb);
            }
            Imgproc.resize(table,scaled,new Size(1400,789));
            Imgproc.cvtColor(scaled,rgb,Imgproc.COLOR_RGBA2RGB);
            return analyze(rgb);
        } finally {
            if (table!=null) table.release();
            rgba.release();
            scaled.release();
            rgb.release();
        }
    }

    // A tablet or wide phone can center the game inside black system bars.
    private Mat content(Mat rgba) {
        Mat sample=new Mat();
        byte[] pixels=new byte[160*90*4];
        try {
            Imgproc.resize(rgba,sample,new Size(160,90));
            sample.get(0,0,pixels);
        } finally {
            sample.release();
        }
        int x0=160, y0=90, x1=0, y1=0;
        for (int y=0; y<90; y++) {
            for (int x=0; x<160; x++) {
                int i=(y*160+x)*4;
                if (((pixels[i]|pixels[i+1]|pixels[i+2])&255)<16) continue;
                x0=Math.min(x0,x); x1=Math.max(x1,x+1);
                y0=Math.min(y0,y); y1=Math.max(y1,y+1);
            }
        }
        if (x1-x0<96 || y1-y0<54) return new Mat(rgba,Range.all(),Range.all());
        return rgba.submat(y0*rgba.rows()/90,y1*rgba.rows()/90,
                x0*rgba.cols()/160,x1*rgba.cols()/160);
    }

    // Sample the action buttons before running three costly forward passes.
    private String button(Mat frame, int x) {
        Mat region=frame.submat(440,482,x,x+30);
        double[] rgb=Core.mean(region).val;
        region.release();
        double r=rgb[0], g=rgb[1], b=rgb[2];
        if (r>155 && g>60 && r-g>20 && r-b>105) return "gold";
        if (r>180 && Math.max(g,b)<80) return "red";
        if (g>135 && g-r>45) return "green";
        if (r>65 && Math.abs(r-g)<15 && Math.abs(r-b)<15) return "grey";
        return "";
    }

    private String analyzeReplay(Mat frame) {
        String last=previous;
        previous="";
        String hand=row(frame.submat(309,432,160,880),true,true);
        // Shifting the input moves repeated ranks off the detector's grid boundaries.
        if (hand.length()!=replay.hand || hand.contains("?"))
            hand=row(frame.submat(309,432,140,860),true,true);
        if (hand.length()!=replay.hand || hand.contains("?")) return "等待清晰手牌";
        String left=replay.left==0 ? "" : row(frame.submat(136,215,146,446),false,true);
        String right=replay.right==0 ? "" : row(frame.submat(136,215,512,812),false,true);
        if (left.length()!=replay.left || right.length()!=replay.right) return "牌面待确认";
        return advise(last,hand,left,right,true);
    }

    private String analyze(Mat frame) {
        String last=previous;
        previous="";
        if (button(frame,225).equals("red") && button(frame,1000).equals("gold")) {
            int minimum=Rules.minimumBid(button(frame,492),button(frame,754));
            if (minimum==0) return "等待确认叫分";
            String hand=row(frame.submat(489,789,0,1400),true,false);
            String advice=Rules.bid(hand,minimum);
            if (advice==null) return "等待清晰手牌";
            previous="B/"+minimum+"/"+hand;
            return last.equals(previous) ? advice : "正在核对牌面";
        }
        String middle=button(frame,534), pass=button(frame,285), play=button(frame,930);
        if (!(middle.equals("gold") || middle.equals("red"))
                || !(pass.equals("gold") || pass.equals("grey"))
                || !(play.equals("green") || play.equals("grey")))
            return "等待出牌回合";
        String hand=row(frame.submat(489,789,0,1400),true,false);
        if (hand.isEmpty() || hand.contains("?")) return "等待清晰手牌";
        String left=row(frame.submat(134,344,260,700),false,false);
        String right=row(frame.submat(134,344,700,1150),false,false);
        if (pass.equals("gold") && left.isEmpty() && right.isEmpty()) return "等待确认上家出牌";
        return advise(last,hand,left,right,false);
    }

    private String advise(String last, String hand, String left, String right, boolean playback) {
        String advice=Rules.suggest(hand,left,right);
        if (advice==null) return "牌面待确认";
        previous=(playback ? "R/" : "")+hand+"/"+left+"/"+right;
        if (!last.equals(previous)) return "正在核对牌面";
        String target=left.isEmpty() ? right : left;
        return (playback ? "回放  " : "")+(target.isEmpty() ? "首出" : "跟 "+Rules.display(target))+"  ·  "+advice;
    }

    private String row(Mat area, boolean mine, boolean playback) {
        Mat blob=Dnn.blobFromImage(area,1.0/255,new Size(416,416),new Scalar(0),false,false);
        List<Mat> outputs=new ArrayList<>();
        try {
            net.setInput(blob);
            net.forward(outputs,net.getUnconnectedOutLayersNames());
            List<Rect2d> boxes=new ArrayList<>();
            List<Float> scores=new ArrayList<>();
            List<Character> ranks=new ArrayList<>();
            for (Mat out:outputs) {
                float[] data=new float[(int)out.total()];
                out.get(0,0,data);
                for (int i=0; i<data.length; i+=out.cols()) {
                    int best=i+5;
                    for (int j=i+6; j<i+out.cols(); j++) if (data[j]>data[best]) best=j;
                    if (data[best]<=.46f) continue;
                    double x=data[i]*area.cols(), y=data[i+1]*area.rows();
                    double w=data[i+2]*area.cols(), h=data[i+3]*area.rows();
                    boxes.add(new Rect2d(x-w/2,y-h/2,w,h));
                    scores.add(data[best]);
                    ranks.add(Rules.RANKS.charAt(best-i-5));
                }
            }
            if (boxes.isEmpty()) return "";
            MatOfRect2d rects=new MatOfRect2d();
            MatOfFloat conf=new MatOfFloat();
            MatOfInt keep=new MatOfInt();
            try {
                rects.fromList(boxes);
                conf.fromList(scores);
                Dnn.NMSBoxes(rects,conf,.46f,.1f,keep);
                TreeMap<Integer,Character> result=new TreeMap<>();
                for (int k:keep.toArray()) {
                    Rect2d box=boxes.get(k);
                    int x=(int)(box.x+box.width/2), y=(int)(box.y+box.height/2);
                    if (playback) {
                        if (mine ? y<17 || y>56 : y<6 || y>36) continue;
                    } else if (mine ? y<43 || y>168 : y<34 || y>106) continue;
                    if (scores.get(k)<.65 || result.put(x,ranks.get(k))!=null) return "?";
                }
                StringBuilder s=new StringBuilder();
                int prev=15;
                for (char c:result.values()) {
                    int rank=Rules.RANKS.indexOf(c);
                    if (mine && rank>prev) return "?";
                    prev=rank;
                    s.append(c);
                }
                // A wrapped row cannot be reliably treated as just the first six cards.
                if (!playback && !mine && s.length()>=6) {
                    for (int k:keep.toArray()) {
                        Rect2d box=boxes.get(k);
                        if (box.y+box.height/2>106 && scores.get(k)>.8f) return "?";
                    }
                }
                return s.toString();
            } finally {
                rects.release(); conf.release(); keep.release();
            }
        } finally {
            area.release(); blob.release();
            for (Mat out:outputs) out.release();
        }
    }
}
