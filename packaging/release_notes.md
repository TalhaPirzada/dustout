Vanish from video calls in a cloud of dust. Dustout is a virtual camera for Zoom, Google Meet and Teams.

## New in 0.2.0

- **Choose your camera.** A new **Camera** menu in the control panel lets you switch at any time, and Dustout remembers your choice.
- **Better automatic choice.** Dustout now prefers a real webcam over a phone or another app's virtual camera.
- **Fixed:** the room and frame-rate status in the control panel could stay frozen until you clicked something.

## Download

| System | File |
|---|---|
| Mac with Apple silicon, macOS 14 or later | the `.dmg` |
| Windows 10 or 11, 64-bit | the `.zip` |

## Before you start

- Install [OBS Studio](https://obsproject.com) 30 or later and start its virtual camera once. Dustout sends its picture through it.
- The apps aren't signed, so your system warns you the first time.
  - **Mac:** drag Dustout to Applications and open it. Click **Done** in the warning (not **Move to Bin**). Then go to System Settings → Privacy & Security, scroll down to Security and click **Open Anyway**.
  - **Windows:** choose **More info → Run anyway**.
- In your meeting app, choose **OBS Virtual Camera** as the camera.

## Good to know

- Hand gestures work on Mac only. Finger snaps, hotkeys and the control panel work on both.
- The Windows app passes an automatic start-up check, but neither it nor its camera menu has been tried with a real webcam or meeting yet.
- The source code is under the MIT licence. The apps include pyvirtualcam, so the downloads as a whole are under the GPLv2.
