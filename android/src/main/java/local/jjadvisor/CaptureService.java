package local.jjadvisor;

import android.app.*;
import android.content.*;
import android.content.res.Configuration;
import android.graphics.*;
import android.graphics.drawable.Icon;
import android.hardware.display.*;
import android.media.*;
import android.media.projection.*;
import android.os.*;
import android.provider.Settings;
import android.util.DisplayMetrics;
import android.view.*;
import android.widget.*;
import static local.jjadvisor.MainActivity.*;

public final class CaptureService extends Service {
    static boolean active;
    static String message="尚未开始";
    private static final String CHANNEL="projection";
    private final Handler main=new Handler(Looper.getMainLooper());
    private final HandlerThread thread=new HandlerThread("CardReader");
    private Handler worker;
    private WindowManager windows;
    private NotificationManager notifications;
    private MediaProjection projection;
    private VirtualDisplay display;
    private volatile ImageReader images;
    private Reader reader;
    private long lastFrame;
    private LinearLayout floating;
    private TextView label;
    private boolean failed;
    private volatile boolean visible=true;
    private final MediaProjection.Callback callback=new MediaProjection.Callback() {
        @Override public void onStop() { stopSelf(); }
        @Override public void onCapturedContentResize(int w,int h) { resize(w,h); }
        @Override public void onCapturedContentVisibilityChanged(boolean shown) {
            visible=shown;
            if (!shown && active) publish("共享窗口不可见");
        }
    };
    private final BroadcastReceiver lock=new BroadcastReceiver() {
        @Override public void onReceive(Context context, Intent intent) { stopSelf(); }
    };

    @Override public IBinder onBind(Intent intent) { return null; }

    @Override public void onCreate() {
        windows=getSystemService(WindowManager.class);
        notifications=getSystemService(NotificationManager.class);
        notifications.createNotificationChannel(new NotificationChannel(CHANNEL,"识别状态",
                NotificationManager.IMPORTANCE_LOW));
        thread.start();
        worker=new Handler(thread.getLooper());
        IntentFilter off=new IntentFilter(Intent.ACTION_SCREEN_OFF);
        if (Build.VERSION.SDK_INT>=33) registerReceiver(lock,off,RECEIVER_NOT_EXPORTED);
        else registerReceiver(lock,off);
    }

    private Notification notification() {
        int flags=PendingIntent.FLAG_IMMUTABLE;
        PendingIntent open=PendingIntent.getActivity(this,0,new Intent(this,MainActivity.class),flags);
        PendingIntent stop=PendingIntent.getService(this,1,
                new Intent(this,CaptureService.class).setAction("stop"),flags);
        return new Notification.Builder(this,CHANNEL).setSmallIcon(R.drawable.cards)
                .setContentTitle("正在识别屏幕").setContentText(message).setContentIntent(open)
                .setVisibility(Notification.VISIBILITY_SECRET).setOnlyAlertOnce(true).setOngoing(true)
                .addAction(new Notification.Action.Builder((Icon)null,"停止识别",stop).build()).build();
    }

    @Override public int onStartCommand(Intent intent,int flags,int id) {
        if (intent==null || "stop".equals(intent.getAction())) {
            stopSelf();
            return START_NOT_STICKY;
        }
        if (active) return START_NOT_STICKY;
        try {
            Intent data=intent.getParcelableExtra("grant");
            if (data==null) throw new IllegalArgumentException();
            message="正在加载模型";
            startForeground(1,notification());
            projection=getSystemService(MediaProjectionManager.class)
                    .getMediaProjection(Activity.RESULT_OK,data);
            projection.registerCallback(callback,main);
            active=true;
            updateOverlay();
            resizeScreen();
        } catch (RuntimeException e) {
            fail("共享未启动，请重新授权");
        }
        return START_NOT_STICKY;
    }

    private void fail(String reason) {
        failed=true;
        message=reason;
        stopSelf();
    }

    private void resizeScreen() {
        if (Build.VERSION.SDK_INT>=30) {
            Rect bounds=windows.getMaximumWindowMetrics().getBounds();
            resize(bounds.width(),bounds.height());
        } else {
            DisplayMetrics metrics=new DisplayMetrics();
            windows.getDefaultDisplay().getRealMetrics(metrics);
            resize(metrics.widthPixels,metrics.heightPixels);
        }
    }

    @Override public void onConfigurationChanged(Configuration config) {
        super.onConfigurationChanged(config);
        if (active && Build.VERSION.SDK_INT<34) resizeScreen();
    }

    private void resize(int width,int height) {
        if (!active || width<=0 || height<=0) return;
        double scale=Math.min(1,1600.0/Math.max(width,height));
        int w=Math.max(1,(int)(width*scale)), h=Math.max(1,(int)(height*scale));
        ImageReader old=images;
        if (old!=null && old.getWidth()==w && old.getHeight()==h) return;
        try {
            int dpi=getResources().getDisplayMetrics().densityDpi;
            images=ImageReader.newInstance(w,h,PixelFormat.RGBA_8888,3);
            images.setOnImageAvailableListener(this::frame,worker);
            if (display==null) {
                display=projection.createVirtualDisplay("JJAdvisor",w,h,dpi,
                        DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,images.getSurface(),null,null);
                if (display==null) throw new IllegalStateException();
            } else {
                display.resize(w,h,dpi);
                display.setSurface(images.getSurface());
            }
            publish("等待牌桌");
        } catch (RuntimeException e) {
            fail("无法采集画面，请重新开始");
        } finally {
            if (old!=null && old!=images) worker.post(old::close);
        }
    }

    private void frame(ImageReader source) {
        if (source!=images) return;
        try (Image image=source.acquireLatestImage()) {
            long now=SystemClock.elapsedRealtime();
            if (image==null || !visible || (reader!=null && now-lastFrame<reader.intervalMillis())) return;
            lastFrame=now;
            if (reader==null) reader=new Reader(getAssets());
            String result=reader.read(image);
            main.post(()->{ if (source==images && visible && !failed) publish(result); });
        } catch (Exception | LinkageError e) {
            main.post(()->{ if (source==images) fail("识别异常，已停止共享"); });
        }
    }

    private void publish(String text) {
        boolean changed=!message.equals(text);
        message=text;
        updateOverlay();
        if (label!=null && changed) label.setText(text);
        if (changed && notifications.areNotificationsEnabled()) notifications.notify(1,notification());
    }

    private void updateOverlay() {
        if (!Settings.canDrawOverlays(this)) {
            removeOverlay();
            return;
        }
        if (floating!=null) return;
        float density=getResources().getDisplayMetrics().density;
        int pad=(int)(12*density);
        floating=new LinearLayout(this);
        floating.setGravity(Gravity.CENTER_VERTICAL);
        floating.setBackground(shape(PANEL,pad));
        label=new TextView(this);
        label.setTextColor(ACCENT);
        label.setTextSize(16);
        label.setText(message);
        label.setMaxWidth(pad*19);
        label.setPadding(pad,0,0,0);
        floating.addView(label);
        Button close=new Button(this);
        close.setText("×");
        close.setTextSize(24);
        close.setTextColor(TEXT);
        close.setBackgroundColor(Color.TRANSPARENT);
        close.setContentDescription("停止识别");
        close.setOnClickListener(v->stopSelf());
        floating.addView(close,pad*4,pad*4);
        WindowManager.LayoutParams params=new WindowManager.LayoutParams(-2,-2,
                WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
                WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE | WindowManager.LayoutParams.FLAG_SECURE,
                PixelFormat.TRANSLUCENT);
        params.gravity=Gravity.TOP|Gravity.CENTER_HORIZONTAL;
        params.y=pad;
        try { windows.addView(floating,params); }
        catch (RuntimeException e) { removeOverlay(); }
    }

    private void removeOverlay() {
        if (floating!=null && floating.isAttachedToWindow()) windows.removeViewImmediate(floating);
        floating=null;
        label=null;
    }

    @Override public void onDestroy() {
        active=false;
        if (!failed) message="已停止识别";
        unregisterReceiver(lock);
        removeOverlay();
        ImageReader old=images;
        images=null;
        if (display!=null) display.release();
        if (old!=null) worker.post(old::close);
        if (projection!=null) {
            projection.unregisterCallback(callback);
            projection.stop();
        }
        thread.quitSafely();
        stopForeground(STOP_FOREGROUND_REMOVE);
        super.onDestroy();
    }
}
