package local.jjadvisor;

import android.app.*;
import android.content.*;
import android.content.pm.PackageManager;
import android.graphics.drawable.GradientDrawable;
import android.media.projection.MediaProjectionManager;
import android.net.Uri;
import android.os.*;
import android.provider.Settings;
import android.view.*;
import android.widget.*;

public final class MainActivity extends Activity {
    static final int BG=0xff0c1322, PANEL=0xff121f33, TEXT=0xffecf4ff,
            MUTED=0xffa3b6ce, ACCENT=0xff57deff, WARN=0xffffbf69;
    private static final int SHARE=1, NOTIFY=2;
    private LinearLayout body;
    private TextView status;
    private Button start, overlay, notifications;
    private final Handler ui=new Handler(Looper.getMainLooper());
    private final Runnable refresh=new Runnable() {
        public void run() {
            boolean active=CaptureService.active;
            status.setText(CaptureService.message);
            start.setText(active ? "停止识别" : "开始识别");
            start.setBackground(shape(active ? WARN : ACCENT,dp(16)));
            overlay.setText("悬浮提示     "+(Settings.canDrawOverlays(MainActivity.this) ? "已允许" : "未允许"));
            notifications.setText("通知栏提示     "+(getSystemService(NotificationManager.class)
                    .areNotificationsEnabled() ? "已允许" : "未允许"));
            ui.postDelayed(this,600);
        }
    };

    static GradientDrawable shape(int color, int radius) {
        GradientDrawable bg=new GradientDrawable();
        bg.setColor(color);
        bg.setCornerRadius(radius);
        return bg;
    }

    private int dp(int value) { return Math.round(value*getResources().getDisplayMetrics().density); }

    private TextView add(String text, int size, int color, int gap, boolean button) {
        TextView v=button ? new Button(this) : new TextView(this);
        v.setText(text);
        v.setTextColor(color);
        v.setTextSize(size);
        if (button) {
            v.setMinHeight(dp(52));
            v.setBackground(shape(PANEL,dp(16)));
        }
        LinearLayout.LayoutParams lp=new LinearLayout.LayoutParams(-1,-2);
        lp.topMargin=dp(gap);
        body.addView(v,lp);
        return v;
    }

    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        ScrollView root=new ScrollView(this);
        root.setBackgroundColor(BG);
        root.setOnApplyWindowInsetsListener((v,i)->{
            v.setPadding(i.getSystemWindowInsetLeft(),i.getSystemWindowInsetTop(),
                    i.getSystemWindowInsetRight(),i.getSystemWindowInsetBottom());
            return i;
        });
        body=new LinearLayout(this);
        body.setOrientation(LinearLayout.VERTICAL);
        body.setPadding(dp(24),dp(28),dp(24),dp(28));
        FrameLayout.LayoutParams lp=new FrameLayout.LayoutParams(
                getResources().getDisplayMetrics().widthPixels>dp(560) ? dp(520) : -1,-2,Gravity.CENTER_HORIZONTAL);
        root.addView(body,lp);
        add("JJ 牌局助手",26,TEXT,0,false);
        status=add("",21,ACCENT,24,false);
        status.setMinLines(2);
        start=(Button)add("",18,BG,8,true);
        start.setOnClickListener(v->{
            if (CaptureService.active) {
                stopService(new Intent(this,CaptureService.class));
                return;
            }
            try {
                startActivityForResult(getSystemService(MediaProjectionManager.class)
                        .createScreenCaptureIntent(),SHARE);
            } catch (RuntimeException e) {
                toast("系统不支持屏幕共享");
            }
        });
        add("每次开始需系统授权，建议仅共享游戏。全屏共享会读取其他应用画面，请在切换前停止。图像仅在本机内存中处理。",15,MUTED,16,false);
        add("可选提示",17,TEXT,26,false);
        overlay=(Button)add("",16,TEXT,12,true);
        overlay.setOnClickListener(v->settings(new Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION,
                Uri.parse("package:"+getPackageName()))));
        notifications=(Button)add("",16,TEXT,10,true);
        notifications.setOnClickListener(v->{
            String permission=android.Manifest.permission.POST_NOTIFICATIONS;
            if (Build.VERSION.SDK_INT>=33 && checkSelfPermission(permission)!=PackageManager.PERMISSION_GRANTED
                    && !getPreferences(0).getBoolean("asked",false)) {
                getPreferences(0).edit().putBoolean("asked",true).apply();
                requestPermissions(new String[]{permission},NOTIFY);
            } else settings(new Intent(Settings.ACTION_APP_NOTIFICATION_SETTINGS)
                    .putExtra(Settings.EXTRA_APP_PACKAGE,getPackageName()));
        });
        setContentView(root);
    }

    private void settings(Intent intent) {
        try { startActivity(intent); }
        catch (RuntimeException e) { toast("请从系统设置管理应用权限"); }
    }

    private void toast(String text) { Toast.makeText(this,text,Toast.LENGTH_SHORT).show(); }

    @Override protected void onResume() { super.onResume(); refresh.run(); }
    @Override protected void onPause() { ui.removeCallbacks(refresh); super.onPause(); }

    @Override protected void onActivityResult(int request,int result,Intent data) {
        super.onActivityResult(request,result,data);
        if (request!=SHARE || CaptureService.active) return;
        if (result!=RESULT_OK || data==null) {
            CaptureService.message="未授权屏幕共享";
            return;
        }
        try {
            startForegroundService(new Intent(this,CaptureService.class).putExtra("grant",data));
        } catch (RuntimeException e) {
            CaptureService.message="无法启动，请在前台重试";
        }
    }
}
