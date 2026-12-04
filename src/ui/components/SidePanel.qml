// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright © 2021-2022 Adrian <adrian.eddy at gmail>

import QtQuick
import QtQuick.Controls as QQC

ResizablePanel {
    height: parent? parent.height - y : 0;
    default property alias data: col.data;
    property alias col: col;
    defaultWidth: 340 * dpiScale;
    property real topPadding: 0;
    property real bottomPadding: 0;

    property bool collapsible: false;
    collapsedWidth: 34 * dpiScale;

    Button {
        id: collapseBtn;
        visible: parent.collapsible && parent.fixedWidth <= 0;
        z: 10;
        y: 6 * dpiScale;
        x: parent.direction === ResizablePanel.HandleRight? parent.width - width - 6 * dpiScale : 6 * dpiScale;
        width: 24 * dpiScale;
        height: 24 * dpiScale;
        leftPadding: 0; rightPadding: 0; topPadding: 0; bottomPadding: 0;
        icon.width: 20 * dpiScale;
        icon.height: 20 * dpiScale;
        iconName: (parent.collapsed === (parent.direction === ResizablePanel.HandleRight))? "chevron-right" : "chevron-left";
        tooltip: parent.collapsed? qsTr("Show panel") : qsTr("Hide panel");
        onClicked: parent.collapsed = !parent.collapsed;
    }

    Flickable {
        visible: !parent.collapsed;
        width: parent.width - 2*x;
        x: 4 * dpiScale;
        y: topPadding;
        height: parent.height - y - parent.bottomPadding;
        clip: true;
        QQC.ScrollIndicator.vertical: QQC.ScrollIndicator { padding: 0; }

        contentHeight: col.height;
        contentWidth: width;
        Column {
            id: col;
            spacing: 5 * dpiScale;
            width: parent.width;
        }
    }
}
