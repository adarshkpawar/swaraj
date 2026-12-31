; Per-user installer: no administrator rights needed.
#ifndef AppVersion
  #define AppVersion "1.0.1"
#endif

[Setup]
AppId={{7C1B6E0A-52B4-4E0D-9C52-53A1A0E5B7D4}
AppName=Swaraj
AppVersion={#AppVersion}
AppPublisher=Swaraj
DefaultDirName={code:DefaultFolder}
DefaultGroupName=Swaraj
DisableProgramGroupPage=yes
DisableDirPage=no
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\release
OutputBaseFilename=Swaraj-{#AppVersion}-Setup
SetupIconFile=..\swaraj\swaraj.ico
UninstallDisplayIcon={app}\Swaraj.exe
LicenseFile=..\LICENSE
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
CloseApplications=yes

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"

[Files]
Source: "..\dist\Swaraj\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Icons]
Name: "{group}\स्वराज (Swaraj)"; Filename: "{app}\Swaraj.exe"
Name: "{group}\Uninstall Swaraj"; Filename: "{uninstallexe}"
Name: "{userdesktop}\स्वराज (Swaraj)"; Filename: "{app}\Swaraj.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\Swaraj.exe"; Description: "Start Swaraj"; Flags: nowait postinstall skipifsilent

[Code]
function DefaultFolder(Param: String): String;
var
  Free, Total: Cardinal;
begin
  { Prefer a D: drive with room for the models; otherwise the user's own programs folder. }
  if DirExists('D:\') and GetSpaceOnDisk('D:\', True, Free, Total) and (Free > 8000) then
    Result := 'D:\Swaraj'
  else
    Result := ExpandConstant('{localappdata}\Programs\Swaraj');
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if (CurUninstallStep = usPostUninstall) and DirExists(ExpandConstant('{app}\data')) then
    if SuppressibleMsgBox('Also delete the downloaded models, settings and chat history?' + #13#10 +
        ExpandConstant('{app}\data'), mbConfirmation, MB_YESNO or MB_DEFBUTTON2, IDNO) = IDYES then
    begin
      DelTree(ExpandConstant('{app}\data'), True, True, True);
      RemoveDir(ExpandConstant('{app}'));
    end;
end;
