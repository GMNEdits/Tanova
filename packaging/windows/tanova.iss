#ifndef AppVersion
  #define AppVersion "0.8.6"
#endif
#ifndef DistDir
  #define DistDir "..\..\dist"
#endif
#ifndef ReleaseDir
  #define ReleaseDir "..\..\target\release"
#endif

[Setup]
AppId=Tanova
AppName=Tanova
AppVersion={#AppVersion}
AppPublisher=Tanova
AppPublisherURL=https://github.com/GMNEdits/Tanova
DefaultDirName={autopf}\Tanova
DefaultGroupName=Tanova
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ChangesAssociations=yes
ChangesEnvironment=yes
Compression=lzma2/max
SolidCompression=yes
SetupIconFile=..\..\assets\icons\tanova.ico
UninstallDisplayIcon={app}\tanova-app.exe,0
OutputDir={#DistDir}
OutputBaseFilename=tanova-v{#AppVersion}-windows-x86_64-setup

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; Flags: unchecked
Name: "associate"; Description: "Associate .tnv projects with Tanova"; Flags: unchecked
Name: "addpath"; Description: "Add Tanova to the current user's PATH"; Flags: unchecked

[Files]
Source: "{#ReleaseDir}\tanova-app.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#ReleaseDir}\tanova-cli.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\assets\icons\tanova.ico"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\LICENSE-MIT"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\LICENSE-APACHE"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\README.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\CHANGELOG.md"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\Tanova"; Filename: "{app}\tanova-app.exe"; IconFilename: "{app}\tanova.ico"
Name: "{autodesktop}\Tanova"; Filename: "{app}\tanova-app.exe"; IconFilename: "{app}\tanova.ico"; Tasks: desktopicon

[Registry]
Root: HKA; Subkey: "Software\Classes\.tnv\OpenWithProgids"; ValueType: string; ValueName: "Tanova.Script"; ValueData: ""; Flags: uninsdeletevalue; Tasks: associate
Root: HKA; Subkey: "Software\Classes\Tanova.Script"; ValueType: string; ValueData: "Tanova Project"; Flags: uninsdeletekey; Tasks: associate
Root: HKA; Subkey: "Software\Classes\Tanova.Script\DefaultIcon"; ValueType: string; ValueData: "{app}\tanova.ico,0"; Tasks: associate
Root: HKA; Subkey: "Software\Classes\Tanova.Script\shell\open\command"; ValueType: string; ValueData: """{app}\tanova-app.exe"" ""%1"""; Tasks: associate

[Code]
const
  EnvironmentKey = 'Environment';
  SettingsKey = 'Software\Tanova\Installer';

function PathEntryPosition(const PathValue, Entry: String): Integer;
begin
  Result := Pos(';' + Lowercase(Entry) + ';', ';' + Lowercase(PathValue) + ';');
end;

procedure CurStepChanged(Step: TSetupStep);
var
  CurrentPath, Entry, Managed: String;
begin
  if (Step <> ssPostInstall) or not WizardIsTaskSelected('addpath') then
    Exit;
  Entry := ExpandConstant('{app}');
  if not RegQueryStringValue(HKCU, EnvironmentKey, 'Path', CurrentPath) then
    CurrentPath := '';
  if PathEntryPosition(CurrentPath, Entry) <> 0 then
    Exit;
  if (CurrentPath <> '') and (CurrentPath[Length(CurrentPath)] <> ';') then
    CurrentPath := CurrentPath + ';';
  if RegWriteExpandStringValue(HKCU, EnvironmentKey, 'Path', CurrentPath + Entry) then
  begin
    Managed := 'ManagedPath:' + Entry;
    RegWriteStringValue(HKCU, SettingsKey, Managed, Entry);
  end;
end;

procedure CurUninstallStepChanged(Step: TUninstallStep);
var
  CurrentPath, Entry, Managed, Recorded: String;
  Index: Integer;
begin
  if Step <> usUninstall then
    Exit;
  Entry := ExpandConstant('{app}');
  Managed := 'ManagedPath:' + Entry;
  if not RegQueryStringValue(HKCU, SettingsKey, Managed, Recorded) then
    Exit;
  if RegQueryStringValue(HKCU, EnvironmentKey, 'Path', CurrentPath) then
  begin
    Index := PathEntryPosition(CurrentPath, Recorded);
    if Index > 0 then
    begin
      if Index + Length(Recorded) <= Length(CurrentPath) then
        Delete(CurrentPath, Index, Length(Recorded) + 1)
      else if Index > 1 then
        Delete(CurrentPath, Index - 1, Length(Recorded) + 1)
      else
        CurrentPath := '';
      if not RegWriteExpandStringValue(HKCU, EnvironmentKey, 'Path', CurrentPath) then
        Exit;
    end;
  end;
  RegDeleteValue(HKCU, SettingsKey, Managed);
end;
